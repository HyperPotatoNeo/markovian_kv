"""Markovian Thinker: token-space sliding window environment for RL training.

Wraps RGMixEnv for dataset/scoring. Implements a sliding window generation
strategy where each window is one TrajectoryStep. Used with branching training
strategy -- each window becomes a separate TrainingSample.

Window loop (Algorithm 2 from docs/methods.md):
  - Window 0: /v1/chat/completions with text messages
  - Windows 1+: Drop first G=stride completion tokens, build
    original_prompt_ids + retained_completion_ids, send via
    /v1/chat/completions/tokens (pre-tokenized endpoint).
  - Each window generates G new tokens (or W for window 0).
  - Stop on: EOS, total >= max_total_tokens, 0-token completion, or error.

All token operations stay in token space -- no decode/re-encode.
Text is accumulated from vLLM responses for scoring only.
"""

import logging
from typing import Optional

from openai import AsyncOpenAI
from openai.types.chat.chat_completion import ChatCompletion

import verifiers as vf
from verifiers.types import (
    Messages,
    RolloutInput,
    SamplingArgs,
    State,
    TrajectoryStep,
    TrajectoryStepTokens,
)

from rg_mix_env import RGMixEnv

logger = logging.getLogger(__name__)


def _extract_logprobs(response: ChatCompletion) -> list[float]:
    """Extract per-token logprobs from a vLLM ChatCompletion response."""
    choice = response.choices[0]
    lp = getattr(choice, "logprobs", None)
    if lp is None:
        return []
    if hasattr(lp, "content") and lp.content is not None:
        return [tok.logprob for tok in lp.content]
    if isinstance(lp, dict) and lp.get("content") is not None:
        return [tok["logprob"] for tok in lp["content"]]
    return []


def _align(logprobs: list[float], n: int) -> list[float]:
    """Align logprobs length to match token count."""
    if len(logprobs) >= n:
        return logprobs[:n]
    return logprobs + [0.0] * (n - len(logprobs))


def _make_step(
    prompt_ids: list[int],
    completion_ids: list[int],
    logprobs: list[float],
    prompt_messages: Messages,
    trajectory_id: str,
    temperature: float,
    overlong_prompt: bool = False,
    is_truncated: bool = False,
) -> TrajectoryStep:
    """Build a TrajectoryStep dict for one window.

    The ``temperature`` field is required by ``branch_rollout()`` to populate
    per-token ``completion_temperatures`` on the resulting TrainingSample.
    """
    tokens = TrajectoryStepTokens(
        prompt_ids=list(prompt_ids),
        prompt_mask=[0] * len(prompt_ids),
        completion_ids=list(completion_ids),
        completion_mask=[1] * len(completion_ids),
        completion_logprobs=list(logprobs),
        overlong_prompt=overlong_prompt,
        is_truncated=is_truncated,
    )
    step: TrajectoryStep = {  # type: ignore[typeddict-unknown-key]
        "prompt": prompt_messages,
        "completion": [],
        "response": None,
        "tokens": tokens,
        "reward": None,
        "advantage": None,
        "is_truncated": is_truncated,
        "trajectory_id": trajectory_id,
        "extras": {},
        "temperature": temperature,
    }
    return step


class SlidingWindowEnv(vf.Environment):
    """Token-space sliding window environment for Markovian Thinker (Method 2).

    Subclasses vf.Environment directly (NOT MultiTurnEnv, whose rollout()
    is @final). Uses RGMixEnv internally for dataset and scoring.
    """

    def __init__(
        self,
        window_size: int = 4096,
        stride: int = 512,
        max_total_tokens: int = 16384,
        num_train_examples: int = 10000,
        num_eval_examples: int = 2048,
        seed: int = 42,
        dataset_path: Optional[str] = None,
    ):
        self.window_size = window_size
        self.stride = stride
        self.max_total_tokens = max_total_tokens

        inner = RGMixEnv(
            num_train_examples=num_train_examples,
            num_eval_examples=num_eval_examples,
            seed=seed,
            dataset_path=dataset_path,
        )
        super().__init__(
            dataset=inner.dataset,
            eval_dataset=inner.eval_dataset,
            system_prompt=inner.system_prompt,
            parser=inner.parser,
            rubric=inner.rubric,
            message_type="chat",
        )

    async def rollout(
        self,
        input: RolloutInput,
        client: AsyncOpenAI,
        model: str,
        sampling_args: SamplingArgs | None = None,
    ) -> State:
        state = await self.init_state(input, client, model, sampling_args)
        prompt_messages: Messages = state["prompt"]
        temperature = (sampling_args or {}).get("temperature", 1.0)
        all_text: list[str] = []

        # -- Window 0: standard chat completion ------------------------------
        sa = dict(sampling_args or {})
        extra_body = dict(sa.pop("extra_body", {}))
        extra_body["return_token_ids"] = True
        sa["logprobs"] = True
        sa["max_completion_tokens"] = self.window_size
        sa.pop("max_tokens", None)
        sa.pop("n", None)

        try:
            response: ChatCompletion = await client.chat.completions.create(
                model=model, messages=prompt_messages, extra_body=extra_body, **sa,
            )
        except Exception as e:
            state["error"] = vf.ModelError(str(e))
            state["is_completed"] = True
            return state

        original_prompt_ids = getattr(response, "prompt_token_ids", None)
        completion_ids = getattr(response.choices[0], "token_ids", None)

        if original_prompt_ids is None or completion_ids is None:
            state["error"] = vf.ModelError(
                "vLLM response missing prompt_token_ids or token_ids."
            )
            state["is_completed"] = True
            return state

        original_prompt_ids = list(original_prompt_ids)
        completion_ids = list(completion_ids)
        P = len(original_prompt_ids)
        W = self.window_size - P

        # Edge case: prompt fills entire window
        if W <= 0:
            logger.warning(f"Prompt ({P} tok) >= window ({self.window_size}). No room.")
            state["trajectory"].append(_make_step(
                original_prompt_ids, [], [], prompt_messages,
                state["trajectory_id"], temperature,
                overlong_prompt=True, is_truncated=True,
            ))
            state["is_completed"] = True
            state["is_truncated"] = True
            state["completion"] = []
            return state

        # Clamp window 0 to W tokens
        if len(completion_ids) > W:
            completion_ids = completion_ids[:W]
        logprobs = _align(_extract_logprobs(response), len(completion_ids))
        text0 = (response.choices[0].message.content or "") if response.choices else ""
        all_text.append(text0)

        state["trajectory"].append(_make_step(
            original_prompt_ids, completion_ids, logprobs,
            prompt_messages, state["trajectory_id"], temperature,
        ))

        all_completion_ids: list[int] = list(completion_ids)
        total_generated = len(completion_ids)

        # Early exit: didn't fill window or hit budget
        if len(completion_ids) < W or total_generated >= self.max_total_tokens:
            state["is_completed"] = True
            _finish(state, all_text)
            return state

        # -- Windows 1+: sliding window with token endpoint ------------------
        G = self.stride

        while total_generated < self.max_total_tokens:
            drop = min(G, len(all_completion_ids))
            retained = all_completion_ids[drop:]
            next_prompt_ids = original_prompt_ids + retained
            gen_tokens = min(G, self.max_total_tokens - total_generated)
            if gen_tokens <= 0:
                break

            body = {
                "model": model,
                "messages": prompt_messages,
                "tokens": next_prompt_ids,
                "max_completion_tokens": gen_tokens,
                "logprobs": True,
                "temperature": temperature,
                "return_token_ids": True,
            }

            try:
                response = await client.post(
                    "/chat/completions/tokens", body=body, cast_to=ChatCompletion,
                )
            except Exception as e:
                logger.warning(f"Window generation failed: {e}")
                state["error"] = vf.ModelError(str(e))
                break

            new_ids = getattr(response.choices[0], "token_ids", None)
            if new_ids is None or len(new_ids) == 0:
                break

            new_ids = list(new_ids)
            new_lp = _align(_extract_logprobs(response), len(new_ids))
            all_text.append(response.choices[0].message.content or "")

            state["trajectory"].append(_make_step(
                next_prompt_ids, new_ids, new_lp,
                prompt_messages, state["trajectory_id"], temperature,
            ))

            all_completion_ids = retained + new_ids
            total_generated += len(new_ids)

            if len(new_ids) < gen_tokens:
                break

        state["is_completed"] = True
        _finish(state, all_text)
        return state


def _finish(state: State, text_parts: list[str]) -> None:
    """Set state['completion'] for rubric scoring."""
    full = "".join(text_parts)
    state["completion"] = [{"role": "assistant", "content": full}] if full else []


def load_environment(
    window_size: int = 4096,
    stride: int = 512,
    max_total_tokens: int = 16384,
    num_train_examples: int = 10000,
    num_eval_examples: int = 2048,
    seed: int = 42,
    dataset_path: Optional[str] = None,
) -> vf.Environment:
    """Entry point for vf.load_environment("sliding-window-env", ...)."""
    return SlidingWindowEnv(
        window_size=window_size,
        stride=stride,
        max_total_tokens=max_total_tokens,
        num_train_examples=num_train_examples,
        num_eval_examples=num_eval_examples,
        seed=seed,
        dataset_path=dataset_path,
    )
