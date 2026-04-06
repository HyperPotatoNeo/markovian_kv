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
        self._tokenizer = None  # lazy-loaded for local tokenization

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

    def _get_tokenizer(self, model: str):
        """Lazy-load tokenizer for local prompt tokenization.

        Avoids hitting the vLLM server's chat.completions endpoint which blocks
        during collective_rpc, serializing request arrival and killing throughput.
        """
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(model)
        return self._tokenizer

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

        # Tokenize prompt locally — avoids hitting vLLM's scheduler which blocks
        # during collective_rpc, serializing request arrival and killing throughput.
        try:
            tokenizer = self._get_tokenizer(model)
            original_prompt_ids = tokenizer.apply_chat_template(
                prompt_messages, add_generation_prompt=True,
            )
        except Exception as e:
            state["error"] = vf.ModelError(f"Local tokenization failed: {e}")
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
