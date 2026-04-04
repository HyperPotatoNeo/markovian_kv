"""FastAPI routes for KV eviction window generation.

Provides /window_generate endpoint that generates text with mid-sequence
KV eviction via the WindowGenerateWorker's collective_rpc method.

Individual requests are transparently auto-batched for higher GPU utilization.
"""

import asyncio
import logging

from fastapi import APIRouter, Request
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()

MAX_BATCH_SIZE = 16
MAX_WAIT_SECONDS = 1.0


class WindowGenerateRequest(BaseModel):
    prompt_ids: list[int]
    window_size: int = 4096
    stride: int = 512
    max_total_tokens: int = 16384
    temperature: float = 1.0
    top_p: float = 0.95


class _RequestBatcher:
    """Accumulates individual window_generate requests and processes them in batch."""

    def __init__(self, max_batch_size: int = MAX_BATCH_SIZE, max_wait: float = MAX_WAIT_SECONDS):
        self.max_batch_size = max_batch_size
        self.max_wait = max_wait
        self._queue: asyncio.Queue[tuple[WindowGenerateRequest, asyncio.Future]] = asyncio.Queue()
        self._started = False

    def _ensure_started(self, app):
        if not self._started:
            self._started = True
            asyncio.create_task(self._worker(app))

    async def submit(self, body: WindowGenerateRequest, app) -> dict:
        self._ensure_started(app)
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        await self._queue.put((body, future))
        return await future

    async def _worker(self, app):
        while True:
            item = await self._queue.get()
            batch = [item]

            deadline = asyncio.get_event_loop().time() + self.max_wait
            while len(batch) < self.max_batch_size:
                remaining = deadline - asyncio.get_event_loop().time()
                if remaining <= 0:
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    batch.append(item)
                except asyncio.TimeoutError:
                    break

            try:
                results = await self._process_batch(app, batch)
                for (_, future), result in zip(batch, results):
                    if not future.done():
                        future.set_result(result)
            except Exception as e:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(e)

    async def _process_batch(
        self, app, batch: list[tuple[WindowGenerateRequest, asyncio.Future]]
    ) -> list[dict]:
        engine = app.state.engine_client
        tokenizer = await engine.get_tokenizer()
        eos_token_id = tokenizer.eos_token_id

        first_body = batch[0][0]
        prompt_ids_list = [b.prompt_ids for b, _ in batch]
        B = len(prompt_ids_list)

        logger.info(
            "Window auto-batch: B=%d, window=%d, stride=%d, max_total=%d",
            B, first_body.window_size, first_body.stride, first_body.max_total_tokens,
        )

        results = await engine.collective_rpc(
            "window_generate_batch",
            args=(
                prompt_ids_list,
                first_body.window_size,
                first_body.stride,
                first_body.max_total_tokens,
                first_body.temperature,
                first_body.top_p,
                eos_token_id,
            ),
        )

        batch_results = results[0]
        responses = []
        for result in batch_results:
            final_text = tokenizer.decode(result["all_token_ids"], skip_special_tokens=True)
            responses.append({
                "all_token_ids": result["all_token_ids"],
                "all_logprobs": result["all_logprobs"],
                "final_text": final_text,
                "segment_boundaries": result["segment_boundaries"],
            })
        return responses


_batcher = _RequestBatcher()


@router.post("/window_generate")
async def window_generate(body: WindowGenerateRequest, request: Request):
    return await _batcher.submit(body, request.app)


# Also register under /v1/ so OpenAI client (base_url="/v1") can reach it
@router.post("/v1/window_generate")
async def window_generate_v1(body: WindowGenerateRequest, request: Request):
    return await _batcher.submit(body, request.app)
