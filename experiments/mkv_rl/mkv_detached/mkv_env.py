"""MkvEnv: Verifiers environment that generates with KV eviction.

Routes generation through /window_generate endpoint on the vLLM server.
Follows the same pattern as SlidingWindowEnv (Phase 2): subclasses
vf.Environment directly and overrides rollout() to avoid issues with
MultiTurnEnv's @final rollout method.

From the trainer's perspective, this produces a standard rollout with a
single TrajectoryStep containing all tokens across all segments.
segment_boundaries are stored in extras for segmented_forward_detached.
"""

import logging
import traceback
from typing import Optional

from openai import AsyncOpenAI
from openai.types.chat.chat_completion import ChatCompletion

import verifiers as vf
from verifiers.types import (
    Messages,
    RolloutInput,
    SamplingArgs,
    State,
    TrajectoryStepTokens,
)

from rg_mix_env import RGMixEnv

logger = logging.getLogger(__name__)


def _make_step(
    prompt_ids: list[int],
    completion_ids: list[int],
    logprobs: list[float],
    prompt_messages: Messages,
    trajectory_id: str,
    temperature: float,
    final_text: str,
    segment_boundaries: list[int] | None = None,
):
    """Build a TrajectoryStep dict for one rollout."""
    tokens = TrajectoryStepTokens(
        prompt_ids=list(prompt_ids),
        prompt_mask=[0] * len(prompt_ids),
        completion_ids=list(completion_ids),
        completion_mask=[1] * len(completion_ids),
        completion_logprobs=list(logprobs),
        overlong_prompt=False,
        is_truncated=False,
    )
    extras = {}
    if segment_boundaries:
        extras["segment_boundaries"] = segment_boundaries

    step = {
        "prompt": prompt_messages,
        "completion": [{"role": "assistant", "content": final_text}] if final_text else [],
        "response": None,
        "tokens": tokens,
        "reward": None,
        "advantage": None,
        "is_truncated": False,
        "trajectory_id": trajectory_id,
        "extras": extras,
        "temperature": temperature,
    }
    return step


class MkvEnv(vf.Environment):
    """Environment that routes generation through /window_generate.

    Subclasses vf.Environment directly (NOT SingleTurnEnv/MultiTurnEnv,
    whose rollout() is @final). Uses RGMixEnv for dataset and scoring.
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
        try:
            return await self._rollout_impl(input, client, model, sampling_args)
        except Exception:
            logger.error("MkvEnv.rollout CRASHED:\n%s", traceback.format_exc())
            raise

    async def _rollout_impl(
        self,
        input: RolloutInput,
        client: AsyncOpenAI,
        model: str,
        sampling_args: SamplingArgs | None = None,
    ) -> State:
        state = await self.init_state(input, client, model, sampling_args)
        prompt_messages: Messages = state["prompt"]
        temperature = (sampling_args or {}).get("temperature", 1.0)

        # Get server URL from client
        oai_client = client.client if hasattr(client, "client") else client
        base_url = str(oai_client.base_url).rstrip("/")
        server_url = base_url.rsplit("/v1", 1)[0] if "/v1" in base_url else base_url

        # Tokenize prompt via /tokenize
        sa = dict(sampling_args or {})
        extra_body = dict(sa.pop("extra_body", {}))
        sa.pop("max_tokens", None)
        sa.pop("n", None)

        try:
            # Use standard chat completion to tokenize (same as SlidingWindowEnv window 0)
            # but we only need the prompt_token_ids, not a generation
            extra_body["return_token_ids"] = True
            sa["logprobs"] = True
            sa["max_completion_tokens"] = 1  # minimal gen, we just need prompt_token_ids

            response: ChatCompletion = await client.chat.completions.create(
                model=model, messages=prompt_messages,
                extra_body=extra_body, **sa,
            )
            original_prompt_ids = getattr(response, "prompt_token_ids", None)
            if original_prompt_ids is None:
                state["error"] = vf.ModelError("vLLM response missing prompt_token_ids")
                state["is_completed"] = True
                return state
            original_prompt_ids = list(original_prompt_ids)

        except Exception as e:
            state["error"] = vf.ModelError(str(e))
            state["is_completed"] = True
            return state

        # Call /window_generate via the OpenAI client.
        # The route is registered at both /window_generate and /v1/window_generate
        # so the client's base_url="/v1" prefix works correctly.
        try:
            request_body = {
                "prompt_ids": original_prompt_ids,
                "window_size": self.window_size,
                "stride": self.stride,
                "max_total_tokens": self.max_total_tokens,
                "temperature": temperature,
                "top_p": (sampling_args or {}).get("top_p", 0.95),
            }

            wg_response = await oai_client.post(
                "/window_generate",
                body=request_body,
                cast_to=object,
            )
            # The response is a httpx.Response wrapper — extract JSON
            if hasattr(wg_response, 'json'):
                result = wg_response.json() if callable(wg_response.json) else wg_response.json
            elif isinstance(wg_response, dict):
                result = wg_response
            else:
                result = dict(wg_response)

        except Exception as e:
            logger.error("window_generate failed: %s\n%s", e, traceback.format_exc())
            state["error"] = vf.ModelError(f"/window_generate failed: {e}")
            state["is_completed"] = True
            return state

        all_token_ids = result.get("all_token_ids", [])
        all_logprobs = result.get("all_logprobs", [])
        final_text = result.get("final_text", "")
        seg_bounds = result.get("segment_boundaries") or None

        # Build trajectory step
        state["trajectory"].append(_make_step(
            original_prompt_ids, all_token_ids, all_logprobs,
            prompt_messages, state["trajectory_id"], temperature,
            final_text, seg_bounds,
        ))

        state["is_completed"] = True
        state["completion"] = [{"role": "assistant", "content": final_text}] if final_text else []
        return state


def load_environment(
    window_size: int = 4096,
    stride: int = 512,
    max_total_tokens: int = 16384,
    num_train_examples: int = 10000,
    num_eval_examples: int = 2048,
    seed: int = 42,
    dataset_path: Optional[str] = None,
    **kwargs,
) -> vf.Environment:
    """Entry point for vf.load_environment("mkv-env", ...)."""
    return MkvEnv(
        window_size=window_size,
        stride=stride,
        max_total_tokens=max_total_tokens,
        num_train_examples=num_train_examples,
        num_eval_examples=num_eval_examples,
        seed=seed,
        dataset_path=dataset_path,
    )
