import asyncio
import random
import time

import tomli_w

from prime_rl.orchestrator.advantage import compute_advantages, compute_kl_gates
from prime_rl.orchestrator.event_loop_lag import EventLoopLagMonitor
from prime_rl.orchestrator.patches import monkey_patch_chat_completion_logprobs, monkey_patch_oai_iterable_types
from prime_rl.orchestrator.trajectories import branch_rollout, interleave_rollout
from prime_rl.transport import TrainingBatch, TrainingSample, setup_training_batch_sender

# This monkey patch is necessary to avoid Pydantic validating fields using typing.Iterable (e.g. in multimodal or tool call messages) lazily which leads to tokenization errors, for more info see https://github.com/PrimeIntellect-ai/prime-rl/pull/1249
monkey_patch_oai_iterable_types()


# This monkey patch is necessary to avoid heavy CPU overhead from constructing the OAI ChatCompletion Pydantic model with logprobs, for more info see https://github.com/PrimeIntellect-ai/prime-rl/pull/1189
monkey_patch_chat_completion_logprobs()

# Import environment before any other imports
import pandas as pd
import verifiers as vf
from loguru import logger
from transformers import AutoTokenizer

from prime_rl.eval.utils import run_context_distillation_baseline_eval, run_evals_subprocess
from prime_rl.orchestrator.buffer import Buffer
from prime_rl.orchestrator.ckpt import Progress, setup_ckpt_manager
from prime_rl.orchestrator.config import BufferConfig, OrchestratorConfig
from prime_rl.orchestrator.scheduler import Scheduler
from prime_rl.orchestrator.utils import (
    compute_teacher_logprobs,
    compute_teacher_logprobs_with_context,
    get_sampling_args,
    get_weight_dir,
    print_benchmark,
    set_semaphore,
)
from prime_rl.utils.client import (
    check_health,
    init_nccl_broadcast,
    maybe_check_has_model,
    reload_weights,
    setup_admin_clients,
    setup_clients,
    setup_inference_pool,
    update_weights,
)
from prime_rl.utils.heartbeat import Heartbeat
from prime_rl.utils.logger import intercept_verifiers_logging, setup_logger
from prime_rl.utils.monitor import setup_monitor
from prime_rl.utils.pydantic_config import parse_argv
from prime_rl.utils.temp_scheduling import compute_temperature
from prime_rl.utils.utils import (
    clean_exit,
    get_env_ids_to_install,
    install_env,
    resolve_latest_ckpt_step,
    to_col_format,
)
from prime_rl.utils.vf import generate_batch, get_completion_len, get_prompt_len, get_seq_len


def _compute_separated_step_metrics(
    train_examples: list[TrainingSample],
    rollout_to_example_indices: list[list[int]],
    has_teacher: bool,
) -> dict[str, float]:
    """Compute per-step-type metrics for multi-step rollouts (e.g. RSADistillEnv).

    For rollouts with >1 example (branching strategy), the first half of steps
    are student steps and the second half are teacher steps (2K total: K student
    + K teacher). Only activates for multi-step rollouts; single-step rollouts
    are ignored.

    Returns wandb-ready dict with keys like rsa_distill/student_reward_mean, etc.
    """
    student_rewards: list[float] = []
    teacher_rewards: list[float] = []
    student_advantages: list[float] = []
    teacher_advantages: list[float] = []
    student_kls: list[float] = []
    teacher_kls: list[float] = []

    for indices in rollout_to_example_indices:
        if len(indices) <= 1:
            continue  # Skip single-step rollouts

        for step_idx, example_idx in enumerate(indices):
            example = train_examples[example_idx]
            is_teacher = step_idx >= len(indices) // 2

            # Rewards and advantages
            if example.reward is not None:
                (teacher_rewards if is_teacher else student_rewards).append(example.reward)
            if example.advantage is not None:
                (teacher_advantages if is_teacher else student_advantages).append(example.advantage)

            # KL: sum(teacher_lp - inference_lp) over completion tokens
            if has_teacher and example.teacher_logprobs is not None:
                prompt_len = len(example.prompt_ids)
                teacher_lps = example.teacher_logprobs[prompt_len:]
                inference_lps = example.completion_logprobs
                min_len = min(len(teacher_lps), len(inference_lps))
                if min_len > 0:
                    # Per-token KL proxy: teacher_lp - student_lp (positive = teacher favors this token more)
                    kl = sum(teacher_lps[i] - inference_lps[i] for i in range(min_len))
                    (teacher_kls if is_teacher else student_kls).append(kl)

    result: dict[str, float] = {}
    if student_rewards:
        result["rsa_distill/student_reward_mean"] = sum(student_rewards) / len(student_rewards)
    if teacher_rewards:
        result["rsa_distill/teacher_reward_mean"] = sum(teacher_rewards) / len(teacher_rewards)
    if student_advantages:
        result["rsa_distill/student_advantage_mean"] = sum(student_advantages) / len(student_advantages)
    if teacher_advantages:
        result["rsa_distill/teacher_advantage_mean"] = sum(teacher_advantages) / len(teacher_advantages)
    if student_kls:
        result["rsa_distill/student_kl_mean"] = sum(student_kls) / len(student_kls)
    if teacher_kls:
        result["rsa_distill/teacher_kl_mean"] = sum(teacher_kls) / len(teacher_kls)

    return result


@clean_exit
@logger.catch(reraise=True)
async def orchestrate(config: OrchestratorConfig):
    # Initialize the logger
    logger = setup_logger(
        config.log.level, log_file=config.output_dir / "logs" / "orchestrator.log" if config.log.file else None
    )
    intercept_verifiers_logging(level=config.log.vf_level)
    logger.info("Starting orchestrator")

    event_loop_lag_monitor = EventLoopLagMonitor()
    event_loop_lag_monitor_task = asyncio.create_task(event_loop_lag_monitor.run())

    # Print warning if running in benchmark mode
    if config.bench:
        logger.warning(f"Running in benchmark mode (max_steps={config.max_steps})")

    # Save configs to output directory
    config_dir = config.output_dir / "control"
    config_dir.mkdir(parents=True, exist_ok=True)
    with open(config_dir / "orch.toml", "wb") as f:
        tomli_w.dump(config.model_dump(exclude_none=True, mode="json"), f)

    # Install environments
    env_ids_to_install = set()
    env_ids_to_install.update(get_env_ids_to_install(config.env))
    if config.eval is not None:
        env_ids_to_install.update(get_env_ids_to_install(config.eval.env))

    for env_id in env_ids_to_install:
        install_env(env_id)

    # Setup inference pool (handles both static and elastic modes)
    inference_pool = await setup_inference_pool(config.client, base_model=config.model.name)

    clients = inference_pool.clients
    admin_clients = inference_pool.admin_clients

    # Setup teacher model client if configured
    teacher_clients = None
    teacher_admin_clients = None
    teacher_model_name = None
    if config.teacher_model:
        logger.info(
            f"Initializing teacher OpenAI client (base_url={', '.join(config.teacher_model.client.base_url)}, "
            f"model={config.teacher_model.model.name})"
        )
        teacher_clients = setup_clients(config.teacher_model.client)
        teacher_admin_clients = setup_admin_clients(config.teacher_model.client)
        teacher_model_name = config.teacher_model.model.name

    # Load tokenizer
    logger.info(f"Initializing tokenizer for {config.model.name}")
    tokenizer = AutoTokenizer.from_pretrained(config.model.name, trust_remote_code=config.model.trust_remote_code)

    # Setup monitor
    logger.info(f"Initializing monitor (wandb={config.wandb}, prime_monitor={config.prime_monitor})")
    monitor = setup_monitor(
        wandb_config=config.wandb,
        prime_config=config.prime_monitor,
        output_dir=config.output_dir,
        tokenizer=tokenizer,
        run_config=config,
    )

    # Setup heartbeat (only on rank 0, orchestrator is single process)
    heart = None
    if config.heartbeat is not None:
        logger.info("Initializing heartbeat")
        heart = Heartbeat(config.heartbeat.url)

    # Load environment and extract dataset
    logger.info(
        f"Loading {len(config.env)} training environment(s) ({', '.join(env.name or env.id for env in config.env)})"
    )
    env = vf.EnvGroup(
        envs=[vf.load_environment(env.id, **env.args) for env in config.env],
        env_names=[env.name or env.id for env in config.env],
        map_kwargs=dict(writer_batch_size=1),  # Set defensively to not error on map operations on large datasets
    )
    env.set_max_seq_len(config.seq_len)
    if config.trajectory_strategy == "interleaved":
        logger.info("Using token prompts in environment to avoid retokenization discrepancies in multi-turn rollouts")
        env.set_interleaved_rollouts(True)
    if config.buffer.skip_verification:
        logger.info("Skipping verification (rewards will be set to 0)")
        env.set_score_rollouts(False)

    # Setup buffer
    logger.info(f"Setting up buffer ({config.buffer})")
    train_dataset = env.get_dataset(seed=config.buffer.seed)
    buffer = Buffer(train_dataset, env.env_names, config.buffer)
    if config.val is not None:
        val_buffer_config = BufferConfig(env_ratios=config.buffer.env_ratios)
        val_dataset = env.get_eval_dataset(seed=val_buffer_config.seed)
        val_buffer = Buffer(val_dataset, env.env_names, val_buffer_config)
    else:
        val_buffer = None

    # Get checkpoint manager
    logger.info(f"Initializing checkpoint manager ({config.ckpt})")
    ckpt_manager = setup_ckpt_manager(config.output_dir, config.ckpt)

    checkpoint_step = None
    if config.ckpt and config.ckpt.resume_step is not None and ckpt_manager is not None:
        if config.ckpt.resume_step == -1:
            checkpoint_step = resolve_latest_ckpt_step(ckpt_manager.ckpt_dir)
        else:
            checkpoint_step = config.ckpt.resume_step

    # Determine if teacher weights should be synced with trainer
    share_teacher_weights = (
        config.teacher_model is not None
        and config.teacher_model.share_teacher_weights
        and teacher_admin_clients is not None
    )

    scheduler = Scheduler(
        client_config=config.client,
        env_configs=config.env,
        buffer=buffer,
        config=config,
        oversampling_factor=config.oversampling_factor,
        max_async_level=config.max_async_level,
        max_off_policy_steps=config.max_off_policy_steps,
        strict_async_level=config.strict_async_level,
        lora_name=config.model.lora.name if config.model.lora else None,
        output_dir=config.output_dir,
        inference_pool=inference_pool,
        teacher_admin_clients=teacher_admin_clients if share_teacher_weights else None,
        teacher_lora_name=config.model.lora.name if config.model.lora and share_teacher_weights else None,
    )

    if checkpoint_step is not None and config.model.lora is not None and config.model.lora.name is not None:
        scheduler.model_name = config.model.lora.name
        for workers in scheduler.workers.values():
            for worker in workers:
                worker.model_name = config.model.lora.name

    await scheduler.start()

    # Check health of the inference pool
    logger.info("Waiting for inference pool to be ready")
    await inference_pool.wait_for_ready(config.model.name)
    # Refresh clients after waiting (elastic mode may have discovered new servers)
    clients = inference_pool.clients
    admin_clients = inference_pool.admin_clients
    logger.success("Inference pool ready")

    # Check health of teacher inference server if configured
    if teacher_admin_clients is not None:
        logger.info("Waiting for teacher inference pool to be ready")
        await check_health(teacher_admin_clients)
        await maybe_check_has_model(
            teacher_clients, teacher_model_name, skip_model_check=config.teacher_model.client.skip_model_check
        )
        logger.success("Teacher inference pool ready")

    # Set up weight broadcast backend
    logger.info(f"Initializing weight broadcast ({config.weight_broadcast})")
    if config.weight_broadcast.type == "nccl":
        await init_nccl_broadcast(
            admin_clients, config.weight_broadcast.host, config.weight_broadcast.port, config.weight_broadcast.timeout
        )

    # Setup training batch sender for sending training examples to trainer
    logger.info(f"Initializing training batch sender ({config.rollout_transport})")
    training_batch_sender = setup_training_batch_sender(config.output_dir, config.rollout_transport)

    # Track last online eval checkpoint step for this process
    last_eval_step = -1

    # Reset weights to base model if starting from scratch
    progress = Progress()

    if checkpoint_step is not None and ckpt_manager is not None:
        ckpt_manager.load(progress, buffer, step=checkpoint_step)
        logger.info(f"Resuming training from checkpoint step {checkpoint_step}")
        scheduler.ckpt_step = progress.step  # Always resume from the latest checkpoint
        if config.eval and config.eval.skip_eval_on_resume:
            last_eval_step = scheduler.ckpt_step
            logger.info(f"Skipping online eval on resume (ckpt_step={scheduler.ckpt_step})")

        # In NCCL mode, skip existence check - weights are broadcasted, not stored on disk
        check_exists = config.weight_broadcast.type != "nccl"
        weights_path = get_weight_dir(config.output_dir, scheduler.ckpt_step, check_exists=check_exists)
        lora_name = config.model.lora.name if config.model.lora else None
        await inference_pool.update_weights(weights_path, lora_name=lora_name, step=scheduler.ckpt_step)
        if share_teacher_weights:
            await update_weights(teacher_admin_clients, weights_path, lora_name=lora_name, step=scheduler.ckpt_step)
    else:
        if config.reload_weights_on_start:
            if config.model.lora is None:
                logger.info("Training from scratch. Resetting weights to base model")
                await reload_weights(admin_clients)
            else:
                logger.info("Training from scratch. Skipping base weight reload because LoRA is enabled")
        else:
            logger.info("Training from scratch. Skipping base weight reload")

    # Iterate over dataset in batches
    max_steps = config.max_steps or int(1e9)
    logger.info(f"Starting orchestrator loop (max_steps={max_steps or 'infinite'})")
    is_first_step = True
    await set_semaphore(config.max_concurrent or -1)

    # Start update policy loop
    update_policy_task = asyncio.create_task(scheduler.update_policy_loop())

    # Track consecutive empty batches for retry logic
    empty_batch_retries = 0
    max_empty_batch_retries = 5

    # Run context distillation baseline eval if configured
    # This evaluates both student (no context) and teacher (with context) before training
    if (
        config.teacher_model is not None
        and config.teacher_model.context is not None
        and config.teacher_model.eval_baseline
        and config.eval is not None
    ):
        logger.info("Running context distillation baseline evaluation before training")
        try:
            await run_context_distillation_baseline_eval(
                clients=clients,
                eval_config=config.eval,
                model_name=config.model.name,
                sampling_config=config.eval.sampling,
                teacher_context=config.teacher_model.context,
                output_dir=config.output_dir,
            )
            logger.success("Context distillation baseline evaluation completed")
        except Exception as e:
            logger.warning(f"Context distillation baseline evaluation failed: {e}")

    while True:
        # Check if this run has been evicted by the trainer
        evicted_path = config.output_dir / "control" / "evicted.txt"
        if evicted_path.exists():
            reason = evicted_path.read_text().strip()
            raise RuntimeError(f"Run evicted by trainer: {reason}")

        # Check if update_policy_task has failed and propagate the exception
        if update_policy_task.done():
            # End all other tasks
            for task in asyncio.all_tasks():
                task.cancel()
            update_policy_task.result()  # Raises if the task failed
        # Capture ckpt_step once for consistency (it's updated by update_policy_loop concurrently)
        ckpt_step = scheduler.ckpt_step

        # Save checkpoint (if we are at an interval step and not at the first or last step)
        is_last_step = config.max_steps is not None and progress.step == config.max_steps - 1
        save_ckpt_time = 0
        if (
            ckpt_manager is not None
            and (config.ckpt and config.ckpt.interval)
            and not (is_first_step or is_last_step)
            and progress.step % config.ckpt.interval == 0
        ):
            logger.info(f"Saving checkpoint at step {progress.step}")
            save_ckpt_start_time = time.perf_counter()
            ckpt_manager.save(progress, buffer, step=progress.step)
            save_ckpt_time = time.perf_counter() - save_ckpt_start_time

        # Break if we have reached the maximum number of steps
        if config.max_steps and progress.step >= config.max_steps:
            break

        logger.info(f"Starting orchestrator step {progress.step}")
        step_start_time = time.perf_counter()

        # Run evals BEFORE training (blocking, in subprocess to isolate event loop)
        # This ensures weights don't change during eval and eval doesn't cause event loop lag
        if (
            config.eval
            and ckpt_step % config.eval.interval == 0
            and ckpt_step > last_eval_step
            and ((ckpt_step == 0 and config.eval.eval_base_model) or ckpt_step > 0)
        ):
            last_eval_step = ckpt_step
            logger.info(f"Running evals for checkpoint step {ckpt_step} (blocking, subprocess)")

            # Pause weight updates during eval and cancel inflight rollouts
            # this avoid doing eval across different checkpoints and avoid congestion
            scheduler.checkpoint_ready.clear()
            scheduler.cancel_all_inflight_rollouts()

            await run_evals_subprocess(
                client_config=config.client,
                eval_config=config.eval,
                model_config=config.model,
                sampling_config=config.eval.sampling,
                reasoning_field=config.eval.reasoning_field,
                output_dir=config.output_dir,
                ckpt_step=ckpt_step,
                step=progress.step,
                max_concurrent=config.max_concurrent or -1,
            )

            # Resume weight updates
            scheduler.checkpoint_ready.set()

        # Schedule generating the training batch
        temperature = compute_temperature(progress.step, config.sampling, config.max_steps)
        scheduler.set_sampling_args(get_sampling_args(config.sampling, temperature=temperature))
        generate_completions_start_time = time.perf_counter()
        train_task = asyncio.create_task(scheduler.generate_batch(step=progress.step))

        # Schedule running validation at the specified interval
        if val_buffer and config.val and progress.step % config.val.interval == 0:
            logger.info(f"Running validation for step {progress.step}")
            val_examples = val_buffer.sample_examples(config.val.num_examples)
            val_task = asyncio.create_task(
                generate_batch(
                    clients=clients,
                    env=env,
                    model_name=config.model.name,
                    examples=val_examples,
                    rollouts_per_example=config.val.rollouts_per_example,
                    sampling_args=get_sampling_args(config.sampling, temperature=temperature),
                    pbar_description="Generating rollouts (val)",
                )
            )
        else:
            val_task = asyncio.create_task(asyncio.sleep(0))  # Dummy task

        # Await train rollouts, process results and write batch to disk to consume by trainer
        await train_task
        generate_completions_time = time.perf_counter() - generate_completions_start_time
        train_rollouts = train_task.result()
        _post_t0 = time.perf_counter()

        # Check if we need full reward baseline (requires computing teacher logprobs before advantages)
        use_full_reward_baseline = (
            config.advantage is not None
            and config.advantage.use_full_reward_baseline
            and config.teacher_model is not None
        )

        # Create train_examples from rollouts
        make_train_example = interleave_rollout if config.trajectory_strategy == "interleaved" else branch_rollout
        train_examples: list[TrainingSample] = []
        rollout_to_example_indices: list[list[int]] = []  # Track which examples came from which rollout
        for train_rollout in train_rollouts:
            train_example = make_train_example(train_rollout)
            if train_example is not None:
                indices = list(range(len(train_examples), len(train_examples) + len(train_example)))
                rollout_to_example_indices.append(indices)
                for te in train_example:
                    if te.reward is None:
                        te.reward = train_rollout["reward"]
                train_examples.extend(train_example)
            else:
                rollout_to_example_indices.append([])
        _post_t1 = time.perf_counter()
        logger.info(
            f"Post-rollout: branch_rollout={_post_t1-_post_t0:.1f}s "
            f"({len(train_rollouts)} rollouts → {len(train_examples)} examples)"
        )

        # Forward KL or reverse KL distillation
        teacher_logprobs_time = 0
        forward_kl_time = 0
        forward_kl_metrics: dict[str, float] = {}
        sft_examples: list[TrainingSample] = []
        teacher_rl_examples: list[TrainingSample] = []
        teacher_rl_rollout_to_example_indices: list[list[int]] = []
        teacher_rl_rewards: list[float] = []

        if config.teacher_model is not None and config.teacher_model.forward_kl:
            # ---- Forward KL: teacher generates, student learns via SFT ----
            forward_kl_start_time = time.perf_counter()
            use_full_reward_baseline = False  # No reverse KL terms in advantage
            teacher_context = config.teacher_model.context

            # 1. Extract unique examples and student prompt_ids from student rollouts
            seen_example_keys: set[tuple[str, int]] = set()
            teacher_examples: list[dict] = []
            student_prompt_ids_by_example: dict[tuple[str, int], list[int]] = {}
            for rollout in train_rollouts:
                key = (rollout["task"], rollout["example_id"])
                if key not in seen_example_keys:
                    seen_example_keys.add(key)
                    example = buffer.example_buffer[rollout["task"]][rollout["example_id"]]
                    teacher_examples.append(example)
                if key not in student_prompt_ids_by_example:
                    first_step = rollout["trajectory"][0]
                    if first_step.get("tokens"):
                        student_prompt_ids_by_example[key] = list(first_step["tokens"]["prompt_ids"])

            # 2. Modify examples with teacher context for teacher generation
            from copy import deepcopy
            teacher_examples_with_context = []
            for example in teacher_examples:
                modified = deepcopy(example)
                if teacher_context and "prompt" in modified:
                    if isinstance(modified["prompt"], str):
                        modified["prompt"] = [
                            {"role": "system", "content": teacher_context},
                            {"role": "user", "content": modified["prompt"]},
                        ]
                    elif isinstance(modified["prompt"], list):
                        has_system = any(msg.get("role") == "system" for msg in modified["prompt"])
                        if has_system:
                            for msg in modified["prompt"]:
                                if msg.get("role") == "system":
                                    msg["content"] = teacher_context
                                    break
                        else:
                            modified["prompt"].insert(0, {"role": "system", "content": teacher_context})
                teacher_examples_with_context.append(modified)

            # 3. Generate teacher rollouts
            logger.info(f"Forward KL: generating teacher rollouts for {len(teacher_examples_with_context)} examples")
            teacher_rollouts_raw = await generate_batch(
                clients=teacher_clients,
                env=env,
                model_name=teacher_model_name,
                examples=teacher_examples_with_context,
                rollouts_per_example=config.rollouts_per_example,
                sampling_args=get_sampling_args(config.sampling, temperature=temperature),
                pbar_description="Generating teacher rollouts (forward KL)",
            )

            # Add temperature to teacher trajectory steps (generate_batch returns
            # raw vf.State which doesn't include temperature unlike env worker output)
            for rollout in teacher_rollouts_raw:
                for step in rollout.get("trajectory", []):
                    if "temperature" not in step:
                        step["temperature"] = temperature

            # 4. Compute reward metrics
            teacher_rewards_list = [r["reward"] for r in teacher_rollouts_raw]
            student_rewards_list = [r["reward"] for r in train_rollouts]
            forward_kl_metrics["forward_kl/teacher_reward"] = (
                sum(teacher_rewards_list) / len(teacher_rewards_list) if teacher_rewards_list else 0
            )
            forward_kl_metrics["forward_kl/student_reward"] = (
                sum(student_rewards_list) / len(student_rewards_list) if student_rewards_list else 0
            )

            # 5. Create SFT TrainingSamples: student prompt + teacher completion
            sft_weight = config.advantage.teacher_tau if config.advantage else 1.0
            teacher_completion_logprobs_for_kl: list[list[float]] = []
            sft_prefill_samples: list[TrainingSample] = []

            # Gate SFT samples by per-group reward gap if configured
            sft_min_gap = config.teacher_model.sft_min_reward_gap
            sft_gated_groups: set[tuple[str, int]] | None = None
            if sft_min_gap is not None:
                student_rewards_by_example: dict[tuple[str, int], list[float]] = {}
                for rollout in train_rollouts:
                    key = (rollout["task"], rollout["example_id"])
                    student_rewards_by_example.setdefault(key, []).append(rollout["reward"])
                teacher_rewards_by_example: dict[tuple[str, int], list[float]] = {}
                for rollout in teacher_rollouts_raw:
                    key = (rollout["task"], rollout["example_id"])
                    teacher_rewards_by_example.setdefault(key, []).append(rollout["reward"])
                sft_gated_groups = set()
                for key in teacher_rewards_by_example:
                    t_avg = sum(teacher_rewards_by_example[key]) / len(teacher_rewards_by_example[key])
                    s_avg = sum(student_rewards_by_example.get(key, [0.0])) / max(len(student_rewards_by_example.get(key, [0.0])), 1)
                    gap = t_avg - s_avg
                    if gap > sft_min_gap:
                        sft_gated_groups.add(key)
                    logger.debug(f"Forward KL gate: {key} teacher_avg={t_avg:.3f} student_avg={s_avg:.3f} gap={gap:.3f} {'PASS' if gap > sft_min_gap else 'SKIP'}")
                logger.info(f"Forward KL: SFT gating enabled (threshold={sft_min_gap}), "
                            f"{len(sft_gated_groups)}/{len(teacher_rewards_by_example)} groups pass")

            for teacher_rollout in teacher_rollouts_raw:
                key = (teacher_rollout["task"], teacher_rollout["example_id"])
                # Skip SFT samples for groups where teacher doesn't outperform student enough
                if sft_gated_groups is not None and key not in sft_gated_groups:
                    continue
                student_prompt = student_prompt_ids_by_example.get(key)
                if student_prompt is None:
                    continue
                trajectory = teacher_rollout["trajectory"]
                if not trajectory or trajectory[0].get("tokens") is None:
                    continue
                has_error = teacher_rollout["error"] is not None

                # Build teacher completion via interleave (handles multi-turn)
                teacher_sample_list = make_train_example(teacher_rollout)
                if not teacher_sample_list:
                    continue
                ts = teacher_sample_list[0]

                sft_sample = TrainingSample(
                    prompt_ids=list(student_prompt),
                    prompt_mask=[False] * len(student_prompt),
                    completion_ids=list(ts.completion_ids),
                    completion_mask=list(ts.completion_mask),
                    completion_logprobs=[0.0] * len(ts.completion_ids),
                    completion_temperatures=list(ts.completion_temperatures),
                    advantage=0.0,
                    sft_weight=sft_weight,
                )
                sft_examples.append(sft_sample)
                teacher_completion_logprobs_for_kl.append(list(ts.completion_logprobs))

                # Prefill sample for computing student logprobs on teacher completion
                sft_prefill_samples.append(TrainingSample(
                    prompt_ids=list(student_prompt),
                    prompt_mask=[False] * len(student_prompt),
                    completion_ids=list(ts.completion_ids),
                    completion_mask=[True] * len(ts.completion_ids),
                    completion_logprobs=[0.0] * len(ts.completion_ids),
                    completion_temperatures=[1.0] * len(ts.completion_ids),
                ))

            logger.info(f"Forward KL: created {len(sft_examples)} SFT samples (sft_weight={sft_weight})")
            if sft_gated_groups is not None:
                total_groups = len(teacher_rewards_by_example)
                forward_kl_metrics["forward_kl/sft_gated_groups"] = len(sft_gated_groups)
                forward_kl_metrics["forward_kl/sft_gated_ratio"] = len(sft_gated_groups) / total_groups if total_groups > 0 else 0

            # 6. Compute student logprobs on teacher completions for forward KL metric
            if sft_prefill_samples:
                student_logprobs_on_teacher = await compute_teacher_logprobs(
                    clients=clients,
                    model_name=config.model.name,
                    samples=sft_prefill_samples,
                )
                forward_kls = []
                for teacher_lps, student_all_lps, prefill_sample in zip(
                    teacher_completion_logprobs_for_kl, student_logprobs_on_teacher, sft_prefill_samples
                ):
                    student_completion_lps = student_all_lps[len(prefill_sample.prompt_ids):]
                    min_len = min(len(teacher_lps), len(student_completion_lps))
                    if min_len > 0:
                        fkl = sum(teacher_lps[i] - student_completion_lps[i] for i in range(min_len))
                        forward_kls.append(fkl)
                if forward_kls:
                    forward_kl_metrics["forward_kl/forward_kl"] = sum(forward_kls) / len(forward_kls)

            # 7. If weight sharing, create teacher RL samples with separate advantages
            if config.teacher_model.share_teacher_weights:
                teacher_rl_rewards = teacher_rewards_list
                for teacher_rollout in teacher_rollouts_raw:
                    teacher_example_list = make_train_example(teacher_rollout)
                    if teacher_example_list is not None:
                        indices = list(range(len(teacher_rl_examples), len(teacher_rl_examples) + len(teacher_example_list)))
                        teacher_rl_rollout_to_example_indices.append(indices)
                        for te in teacher_example_list:
                            if te.reward is None:
                                te.reward = teacher_rollout["reward"]
                        teacher_rl_examples.extend(teacher_example_list)
                    else:
                        teacher_rl_rollout_to_example_indices.append([])
                logger.info(f"Forward KL: created {len(teacher_rl_examples)} teacher RL samples (weight sharing)")

            forward_kl_time = time.perf_counter() - forward_kl_start_time
            logger.debug(f"Forward KL processing completed in {forward_kl_time:.2f}s")

        elif config.teacher_model is not None:
            # ---- Reverse KL: compute teacher logprobs on student completions ----
            teacher_logprobs_list: list[list[float]] | None = None
            logger.info(f"Computing teacher logprobs for {len(train_examples)} training examples")
            teacher_logprobs_start_time = time.perf_counter()

            if config.teacher_model.context is not None:
                logger.debug("Using context distillation mode for teacher logprobs")
                teacher_logprobs_list = await compute_teacher_logprobs_with_context(
                    clients=teacher_clients,
                    model_name=teacher_model_name,
                    samples=train_examples,
                    tokenizer=tokenizer,
                    teacher_context=config.teacher_model.context,
                )
                for train_example, completion_logprobs in zip(train_examples, teacher_logprobs_list):
                    prompt_logprobs = [0.0] * len(train_example.prompt_ids)
                    train_example.teacher_logprobs = prompt_logprobs + completion_logprobs
            else:
                teacher_logprobs_list = await compute_teacher_logprobs(
                    clients=teacher_clients,
                    model_name=teacher_model_name,
                    samples=train_examples,
                )
                for train_example, teacher_logprobs in zip(train_examples, teacher_logprobs_list):
                    train_example.teacher_logprobs = teacher_logprobs

            teacher_logprobs_time = time.perf_counter() - teacher_logprobs_start_time
            logger.debug(f"Computed teacher logprobs in {teacher_logprobs_time:.2f}s")

        # Compute advantages
        rewards = [rollout["reward"] for rollout in train_rollouts]
        completion_lens = [get_completion_len(rollout) for rollout in train_rollouts]

        if use_full_reward_baseline:
            # For full reward baseline, we need teacher and inference logprobs per rollout
            # Extract completion logprobs (inference logprobs) from train_examples
            # Use the first example from each rollout (for interleaved, there's only one)
            inference_logprobs_per_rollout: list[list[float]] = []
            teacher_logprobs_per_rollout: list[list[float]] = []
            for indices in rollout_to_example_indices:
                if indices:
                    # Get completion logprobs from the first train_example for this rollout
                    example = train_examples[indices[0]]
                    inference_logprobs_per_rollout.append(example.completion_logprobs)
                    # Get teacher logprobs (completion portion only) for this rollout
                    if example.teacher_logprobs is not None:
                        # Teacher logprobs include prompt (zeros) + completion
                        teacher_completion_lps = example.teacher_logprobs[len(example.prompt_ids) :]
                        teacher_logprobs_per_rollout.append(teacher_completion_lps)
                    else:
                        teacher_logprobs_per_rollout.append([0.0] * len(example.completion_logprobs))
                else:
                    # Rollout produced no examples, use empty lists
                    inference_logprobs_per_rollout.append([])
                    teacher_logprobs_per_rollout.append([])

            advantages = compute_advantages(
                rewards,
                completion_lens,
                config.rollouts_per_example,
                config.advantage,
                teacher_logprobs=teacher_logprobs_per_rollout,
                inference_logprobs=inference_logprobs_per_rollout,
            )
        else:
            advantages = compute_advantages(
                rewards,
                completion_lens,
                config.rollouts_per_example,
                config.advantage,
            )

        # Compute KL gates if kl_only_incorrect is enabled
        kl_gates = None
        if config.advantage is not None and config.advantage.kl_only_incorrect:
            kl_gates = compute_kl_gates(rewards, config.rollouts_per_example)

        # Assign advantages (and kl_gates) to train_examples
        # Skip if already set by the env (e.g. RSAgent per_step_grpo)
        for rollout_idx, indices in enumerate(rollout_to_example_indices):
            for idx in indices:
                if train_examples[idx].advantage is None:
                    train_examples[idx].advantage = advantages[rollout_idx]
                if kl_gates is not None and train_examples[idx].kl_gate is None:
                    train_examples[idx].kl_gate = kl_gates[rollout_idx]

        # Extend train_examples with forward KL samples (SFT + teacher RL)
        if sft_examples:
            train_examples.extend(sft_examples)
        if teacher_rl_examples:
            # Compute teacher advantages within teacher group
            teacher_completion_lens = [get_completion_len(r) for r in teacher_rollouts_raw]
            teacher_advantages = compute_advantages(
                teacher_rl_rewards,
                teacher_completion_lens,
                config.rollouts_per_example,
                config.advantage,
            )
            for rollout_idx, indices in enumerate(teacher_rl_rollout_to_example_indices):
                for idx in indices:
                    if teacher_rl_examples[idx].advantage is None:
                        teacher_rl_examples[idx].advantage = teacher_advantages[rollout_idx]
            train_examples.extend(teacher_rl_examples)

        training_batch = TrainingBatch(
            examples=train_examples,
            step=progress.step,
        )

        # Retry with exponential backoff if batch is empty (e.g., inference temporarily unavailable)
        if len(training_batch.examples) == 0:
            empty_batch_retries += 1
            if empty_batch_retries >= max_empty_batch_retries:
                raise RuntimeError(
                    f"Step {progress.step} failed after {max_empty_batch_retries} consecutive empty batches"
                )
            backoff = min(30 * (2 ** (empty_batch_retries - 1)), 300)  # 30s, 60s, 120s, 240s, 300s cap
            logger.warning(
                f"Step {progress.step} produced 0 training samples "
                f"(attempt {empty_batch_retries}/{max_empty_batch_retries}). Retrying in {backoff}s..."
            )
            # Cancel validation task to avoid accumulating background tasks
            val_task.cancel()
            await asyncio.sleep(backoff)
            continue

        # Reset retry counter on successful batch
        empty_batch_retries = 0
        _send_t0 = time.perf_counter()
        training_batch_sender.send(training_batch)
        _send_t1 = time.perf_counter()
        logger.info(f"Post-rollout: batch_send={_send_t1-_send_t0:.1f}s ({len(train_examples)} examples)")

        # Await and process val results
        await val_task
        val_outputs = val_task.result()

        # Gather metrics in dataframes
        results_df = pd.DataFrame(
            {
                "example_id": [rollout["example_id"] for rollout in train_rollouts],
                "task": [rollout["task"] for rollout in train_rollouts],
                "reward": [rollout["reward"] for rollout in train_rollouts],
                "is_truncated": [rollout["is_truncated"] for rollout in train_rollouts],
                "error": [rollout["error"] for rollout in train_rollouts],
                "completion_len": [get_completion_len(rollout) for rollout in train_rollouts],
                "prompt_len": [get_prompt_len(rollout) for rollout in train_rollouts],
                "seq_len": [get_seq_len(rollout) for rollout in train_rollouts],
                "num_turns": [len(rollout["trajectory"]) for rollout in train_rollouts],
                "generation_ms": [rollout["timing"]["generation_ms"] for rollout in train_rollouts],
                "scoring_ms": [rollout["timing"]["scoring_ms"] for rollout in train_rollouts],
            }
        )

        # Gather individual reward function metrics
        metrics_df = pd.DataFrame([rollout["metrics"] for rollout in train_rollouts])

        val_results_df = (
            pd.DataFrame(
                {
                    "example_id": [rollout["input"]["example_id"] for rollout in val_outputs],
                    "task": [rollout["input"]["task"] for rollout in val_outputs],
                    "reward": [rollout["reward"] for rollout in val_outputs],
                }
            )
            if val_outputs is not None
            else None
        )

        # Update progress metrics and throughput
        num_tokens = int(results_df.seq_len.sum())
        progress.total_tokens += num_tokens
        progress.total_samples += config.batch_size
        progress.total_problems += config.batch_size // config.rollouts_per_example
        throughput = num_tokens / generate_completions_time

        # Compute solve all and none tensors
        solve_all = (
            results_df.groupby("example_id")
            .apply(lambda x: x.reward.sum() == config.rollouts_per_example, include_groups=False)
            .mean()
        )
        solve_none = results_df.groupby("example_id").apply(lambda x: x.reward.sum() == 0, include_groups=False).mean()
        effective_batch_size = 1 - solve_none - solve_all

        step_time = time.perf_counter() - step_start_time
        to_log = {
            # Progress metrics
            "progress/tokens": num_tokens,
            "progress/samples": config.batch_size,
            "progress/problems": config.batch_size // config.rollouts_per_example,
            "progress/total_tokens": progress.total_tokens,
            "progress/total_samples": progress.total_samples,
            "progress/total_problems": progress.total_problems,
            "progress/ckpt_step": ckpt_step,  # Shared W&B axis
            # Sequence length metrics
            "seq_len/mean": results_df.groupby("example_id").seq_len.mean().mean(),
            "seq_len/max": results_df.groupby("example_id").seq_len.mean().max(),
            "seq_len/min": results_df.groupby("example_id").seq_len.mean().min(),
            "prompt_len/mean": results_df.groupby("example_id").prompt_len.mean().mean(),
            "prompt_len/max": results_df.groupby("example_id").prompt_len.mean().max(),
            "prompt_len/min": results_df.groupby("example_id").prompt_len.mean().min(),
            "completion_len/mean": results_df.groupby("example_id").completion_len.mean().mean(),
            "completion_len/max": results_df.groupby("example_id").completion_len.mean().max(),
            "completion_len/min": results_df.groupby("example_id").completion_len.mean().min(),
            "is_truncated/mean": results_df.groupby("example_id").is_truncated.mean().mean(),
            "is_truncated/max": results_df.groupby("example_id").is_truncated.mean().max(),
            "is_truncated/min": results_df.groupby("example_id").is_truncated.mean().min(),
            # Turn metrics
            "num_turns/mean": results_df.groupby("example_id").num_turns.mean().mean(),
            "num_turns/max": results_df.groupby("example_id").num_turns.mean().max(),
            "num_turns/min": results_df.groupby("example_id").num_turns.mean().min(),
            # Verifier timing metrics
            "generation_ms/mean": results_df.groupby("example_id").generation_ms.mean().mean(),
            "generation_ms/max": results_df.groupby("example_id").generation_ms.mean().max(),
            "generation_ms/min": results_df.groupby("example_id").generation_ms.mean().min(),
            "scoring_ms/mean": results_df.groupby("example_id").scoring_ms.mean().mean(),
            "scoring_ms/max": results_df.groupby("example_id").scoring_ms.mean().max(),
            "scoring_ms/min": results_df.groupby("example_id").scoring_ms.mean().min(),
            # Performance metrics
            "perf/throughput": throughput,
            # Train reward
            "reward/mean": results_df.reward.mean(),
            "sampling/temperature": temperature,
            # Batch metrics
            "batch/solve_none": solve_none,
            "batch/solve_all": solve_all,
            "batch/effective_batch_size": effective_batch_size,
            # Error metrics
            "error/mean": (~results_df.error.isna()).mean(),
            **{
                f"error/{error}": error_rate
                for error, error_rate in results_df.error.dropna().value_counts(normalize=True).items()
            },
            # Env metrics
            **{f"metrics/{metric}": metrics_df[metric].mean() for metric in metrics_df.columns},
            # Time metrics
            "time/step": step_time,
            "time/generate_completions": generate_completions_time,
            "time/teacher_logprobs": teacher_logprobs_time,
            "time/forward_kl": forward_kl_time,
            "time/save_ckpt": save_ckpt_time,
            # Forward KL metrics
            **forward_kl_metrics,
            # Scheduler metrics
            **scheduler.get_metrics(),
            # Buffer metrics
            **buffer.get_metrics(),
            # Event loop lag metrics
            **event_loop_lag_monitor.get_metrics(),
            # W&B axis
            "step": progress.step,
        }

        # If more than one env, add per-env metrics
        if results_df.task.nunique() > 1:
            per_env_reward = results_df.groupby("task").reward.mean().to_dict()
            to_log.update({f"reward/{env}": reward for env, reward in per_env_reward.items()})

            per_env_ratio = results_df.task.value_counts(normalize=True).to_dict()
            to_log.update({f"batch/{env}": ratio for env, ratio in per_env_ratio.items()})

        # Compute separated student/teacher metrics for multi-step rollouts (e.g. RSADistillEnv)
        # Only activates when rollouts produce multiple examples via branching strategy
        if config.trajectory_strategy == "branching":
            separated_metrics = _compute_separated_step_metrics(
                train_examples, rollout_to_example_indices, config.teacher_model is not None
            )
            to_log.update(separated_metrics)

        # Optionally, add val metrics
        if val_results_df is not None:
            to_log.update({"val_reward/mean": val_results_df.reward.mean()})

            if val_results_df.task.nunique() > 1:
                per_env_reward = val_results_df.groupby("task").reward.mean().to_dict()
                to_log.update({f"val_reward/{env}": reward for env, reward in per_env_reward.items()})

                per_env_ratio = val_results_df.task.value_counts(normalize=True).to_dict()
                to_log.update({f"val_batch/{env}": ratio for env, ratio in per_env_ratio.items()})

        # Log metrics to monitor(s)
        monitor.log(to_log)

        # Log samples to monitor(s) if enabled
        subset_train_rollouts = random.sample(train_rollouts, min(8, len(train_rollouts)))
        monitor.log_samples(subset_train_rollouts, step=progress.step)

        # Log distributions (rewards, advantages) if enabled
        monitor.log_distributions(
            distributions={
                "rewards": rewards,
                "advantages": advantages,
            },
            step=progress.step,
        )

        step_message = f"Step {progress.step} | Time: {step_time:.2f}s | Reward: {results_df.reward.mean():.4f} |{f' Val. Reward: {val_results_df.reward.mean():.4f} |' if val_results_df is not None else ''} Throughput: {throughput:.1f} tokens/s | Seq. Length: {results_df.groupby('example_id').seq_len.mean().mean():.1f} tokens/sample | Async Level: {scheduler.async_level} | Max. Off-Policy Level: {scheduler.max_off_policy_level}"
        logger.success(step_message)

        # Increment step
        progress.step += 1
        is_first_step = False

        event_loop_lag_monitor.reset()

        # Send heartbeat if configured
        if heart is not None:
            heart.beat()

    if config.eval:
        logger.info("Running final evals (subprocess)")
        await run_evals_subprocess(
            client_config=config.client,
            eval_config=config.eval,
            model_config=config.model,
            sampling_config=config.eval.sampling,
            reasoning_field=config.eval.reasoning_field,
            output_dir=config.output_dir,
            ckpt_step=scheduler.ckpt_step,
            step=progress.step,
            max_concurrent=config.max_concurrent or -1,
        )

    # Log final (immutable) samples and distributions to monitor(s)
    monitor.log_final_samples()
    monitor.save_final_summary()

    # Write final checkpoint
    if ckpt_manager is not None:
        logger.info("Writing final checkpoint")
        ckpt_manager.save(progress, buffer, step=progress.step)

    # Close training batch sender
    training_batch_sender.close()

    # Stop env workers
    await scheduler.stop()

    # Stop inference pool
    await inference_pool.stop()

    # Cancel event loop lag monitor task
    event_loop_lag_monitor_task.cancel()

    logger.success("Orchestrator finished.")

    # Optionally, print benchmark table
    if config.bench:
        print_benchmark(to_col_format(monitor.history))


def main():
    """Main entry-point for orchestrator. Run using `uv run orchestrator`"""

    asyncio.run(orchestrate(parse_argv(OrchestratorConfig)))


if __name__ == "__main__":
    main()
