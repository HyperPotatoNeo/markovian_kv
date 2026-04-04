import msgspec


# Orchestrator -> Packer
class TrainingSample(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    """A single training example."""

    prompt_ids: list[int]
    prompt_mask: list[bool]
    completion_ids: list[int]
    completion_mask: list[bool]
    completion_logprobs: list[float]
    completion_temperatures: list[float]  # Per-token temperatures used during generation
    teacher_logprobs: list[float] | None = None
    advantage: float | None = None
    reward: float | None = None
    kl_gate: float | None = None  # Per-sample KL gate (1 - group_task_mean) for kl_only_incorrect
    sft_weight: float | None = None  # Per-sample SFT weight for forward KL distillation
    prompt_text: str | None = None  # Original prompt text for context distillation

    # MKV/Compaction training: cumulative completion token counts at end of each segment
    # e.g. [2048, 4096, 6144] means segment 0 had 2048 tokens, segment 1 had 2048 more, etc.
    segment_boundaries: list[int] | None = None


class TrainingBatch(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    """A batch of training examples with metadata for transport."""

    examples: list[TrainingSample]
    step: int
    run_idx: int | None = None


# Packer -> Trainer
class MicroBatch(msgspec.Struct, array_like=True, gc=False, omit_defaults=True):
    """A micro batch of data for training."""

    input_ids: list[int]
    loss_mask: list[bool]
    advantages: list[float]
    inference_logprobs: list[float]
    position_ids: list[int]
    temperatures: list[float]  # Per-token temperatures used during generation
    teacher_logprobs: list[float] | None = None
    kl_gates: list[float] | None = None  # Per-token KL gates for kl_only_incorrect
    sft_weights: list[float] | None = None  # Per-token SFT weights for forward KL distillation
    lora_num_tokens: list[int] | None = None

    # MKV/Compaction training: cumulative completion token counts at end of each segment
    segment_boundaries: list[int] | None = None
