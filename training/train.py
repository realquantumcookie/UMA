import os
import sys
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import copy
import functools

import hydra
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from omegaconf import DictConfig, OmegaConf, open_dict
import wandb
from tqdm import tqdm
import numpy as np
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import set_seed
import time

from unienv_data.batches import CombinedBatch
from unienv_data.integrations.pytorch import UniEnvAsPyTorchDataset
from uma.data.sampling import DatasetWeightedRandomSampler, dataset_sample_weights
from uma.policy.input_output import UMAImageContext
from uma.policy.masked_policy import UMAActor

from uma.policy.base import PolicyActor
from uma.policy.checkpoint import ActorCheckPointer
from uma.inference import resolve_checkpoint

from unienv_interface.space import BoxSpace
from unienv_interface.backends.pytorch import PyTorchComputeBackend

log = logging.getLogger(__name__)


def compute_accelerated_scheduler_steps(
    *,
    num_batches: int,
    num_epochs: int,
    gradient_accumulation_steps: int,
    num_processes: int,
    split_batches: bool,
) -> tuple[int, int, int]:
    """Return prepared batches/rank, scheduler steps/epoch, and total steps.

    ``AcceleratedScheduler`` advances the underlying scheduler once per process
    after each synchronized optimizer update when batches are sharded.  When
    batches are split instead, it advances once.  The scheduler horizon must
    include that multiplier; dividing by the world size here and allowing
    Accelerate to multiply again makes a cosine schedule run past its endpoint.
    """
    if num_batches <= 0:
        raise ValueError(f"num_batches must be positive, got {num_batches}")
    if num_epochs <= 0:
        raise ValueError(f"num_epochs must be positive, got {num_epochs}")
    if gradient_accumulation_steps <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be positive, "
            f"got {gradient_accumulation_steps}"
        )
    if num_processes <= 0:
        raise ValueError(f"num_processes must be positive, got {num_processes}")

    if split_batches:
        prepared_batches_per_rank = num_batches
        scheduler_step_multiplier = 1
    else:
        prepared_batches_per_rank = math.ceil(num_batches / num_processes)
        scheduler_step_multiplier = num_processes

    optimizer_steps_per_rank = math.ceil(
        prepared_batches_per_rank / gradient_accumulation_steps
    )
    scheduler_steps_per_epoch = optimizer_steps_per_rank * scheduler_step_multiplier
    return (
        prepared_batches_per_rank,
        scheduler_steps_per_epoch,
        num_epochs * scheduler_steps_per_epoch,
    )


def redact_sensitive_config(value: Any) -> Any:
    """Return a log-safe configuration container without credential values."""
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            normalized = str(key).lower()
            if any(marker in normalized for marker in ("api_key", "password", "secret", "access_token")):
                redacted[key] = "<redacted>"
            else:
                redacted[key] = redact_sensitive_config(item)
        return redacted
    if isinstance(value, list):
        return [redact_sensitive_config(item) for item in value]
    return value


def _dataloader_worker_init(nice: int, worker_id: int) -> None:
    """Lower the dataloader workers' CPU priority by ``nice``.

    The main training processes are launch-bound (one busy core each); when
    the workers oversubscribe the job's cores, a positive niceness keeps the
    main processes from waiting for CPU behind them.
    """
    if nice > 0:
        os.nice(nice)


def compute_linear_warmup_weight(
    *,
    optimizer_step: int,
    initial_weight: float,
    final_weight: float,
    warmup_steps: int,
) -> float:
    """Linearly interpolate an auxiliary-loss weight over optimizer steps."""
    if optimizer_step < 0:
        raise ValueError(f"optimizer_step must be non-negative, got {optimizer_step}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    if warmup_steps == 0:
        return float(final_weight)
    progress = min(float(optimizer_step) / float(warmup_steps), 1.0)
    return float(initial_weight) + progress * (
        float(final_weight) - float(initial_weight)
    )

def train_epoch(
    model: UMAActor,
    train_loader: DataLoader,
    accelerator: Accelerator,
    cfg: DictConfig,
    epoch: int
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    diagnostic_totals: dict[str, Any] = {}  # device tensors (see check_finite_losses)
    num_batches = len(train_loader)
    optimizer_steps = 0
    grad_accum_steps = max(1, int(cfg.accelerate.get("gradient_accumulation_steps", 1)))
    num_update_steps_per_epoch = max(1, math.ceil(num_batches / grad_accum_steps))
    epoch_start_time = time.monotonic()
    if model.optimizer is not None:
        model.optimizer.zero_grad()

    progress_bar = tqdm(
        train_loader,
        desc=f"Epoch {epoch+1}/{cfg.num_epochs}",
        leave=False,
        disable=not accelerator.is_local_main_process or cfg.disable_tqdm
    )

    for batch_idx, (context, additional_context_items, obs) in enumerate(progress_bar):
        if "motion_readout_loss" in model.loss_weights:
            schedule_cfg = cfg.get("motion_readout_loss_schedule", None)
            if schedule_cfg is not None:
                current_optimizer_step = (
                    epoch * num_update_steps_per_epoch + optimizer_steps
                )
                model.loss_weights["motion_readout_loss"] = (
                    compute_linear_warmup_weight(
                        optimizer_step=current_optimizer_step,
                        initial_weight=schedule_cfg.initial_weight,
                        final_weight=schedule_cfg.final_weight,
                        warmup_steps=schedule_cfg.warmup_steps,
                    )
                )
        # Update model with accelerator
        with accelerator.accumulate(*model.nets.values()):
            # Losses stay on the device (no per-step CPU-GPU sync); they are
            # read, and checked for non-finite values, at log time.
            losses = model.update(
                context, obs, None, additional_context_items,
                accelerator=accelerator,
                max_grad_norm=cfg.model.actor_config.get('max_grad_norm', 10.0),
                sync_losses=False,
            )
        if "motion_readout_loss" in model.loss_weights:
            losses["motion_readout_loss_weight"] = float(
                model.loss_weights["motion_readout_loss"]
            )
        for name, value in losses.items():
            diagnostic_totals[name] = diagnostic_totals.get(name, 0.0) + value
        if batch_idx == 0 and accelerator.is_main_process:
            log.info(
                "First training batch completed: image_shape=%s wrist_shape=%s "
                "action_shape=%s flow_shape=%s total_loss=%.6g",
                tuple(context["image"]["token_data"].shape),
                tuple(context["gripper_image"]["token_data"].shape),
                tuple(obs["action"]["token_data"].shape),
                tuple(obs["flow"]["token_data"].shape),
                float(losses["total_loss"]),
            )
        if accelerator.sync_gradients:
            optimizer_steps += 1
        
        # Accumulate total loss
        batch_loss = losses["total_loss"]
        total_loss += batch_loss
        
        # Update progress bar (reads the losses: only when it is shown)
        if accelerator.is_local_main_process and not progress_bar.disable:
            progress_bar.set_postfix({
                "loss": f"{batch_loss:.4f}",
                "avg_loss": f"{total_loss / (batch_idx + 1):.4f}"
            })
        
        # Log metrics
        if batch_idx > 0 and batch_idx % cfg.log_interval == 0:
            # Any non-finite step since the last log shows up in the running totals.
            check_finite_losses(diagnostic_totals, epoch=epoch, batch_idx=batch_idx)
        if batch_idx > 0 and batch_idx % cfg.log_interval == 0 and accelerator.is_main_process:
            losses = {name: float(value) for name, value in losses.items()}
            batch_loss = losses["total_loss"]
            step = epoch * num_update_steps_per_epoch + optimizer_steps
            elapsed = max(time.monotonic() - epoch_start_time, 1e-6)
            log.info(
                "Epoch %d/%d batch %d/%d optimizer_step=%d loss=%.4f avg_loss=%.4f batches_per_second=%.3f",
                epoch + 1,
                cfg.num_epochs,
                batch_idx,
                num_batches,
                step,
                batch_loss,
                float(total_loss) / (batch_idx + 1),
                (batch_idx + 1) / elapsed,
            )
            component_losses = ", ".join(
                f"{name}={float(value):.6g}"
                for name, value in sorted(losses.items())
                if name != "total_loss"
            )
            component_averages = ", ".join(
                f"{name}={float(value) / (batch_idx + 1):.6g}"
                for name, value in sorted(diagnostic_totals.items())
                if name != "total_loss"
            )
            learning_rates = [
                float(group["lr"]) for group in model.optimizer.param_groups
            ]
            log.info(
                "Training diagnostics: epoch=%d batch=%d losses={%s} "
                "running_avg={%s} learning_rates=%s",
                epoch + 1,
                batch_idx,
                component_losses,
                component_averages,
                learning_rates,
            )
            if wandb.run:
                losses_dict = {
                    f"train/{loss_name}": loss_value
                    for loss_name, loss_value in losses.items()
                }
                wandb.log({
                    "train/step": step,
                    **losses_dict,
                })
    
    check_finite_losses(diagnostic_totals, epoch=epoch, batch_idx=num_batches - 1)
    return float(total_loss) / num_batches


def check_finite_losses(diagnostic_totals: Dict[str, Any], *, epoch: int, batch_idx: int) -> None:
    """Check the running totals for non-finite values (some step since the last check had one).

    A non-finite loss (a ``*loss*`` entry, which the optimizer steps on) raises.
    A non-finite metric (computed without gradients) is only logged, and its
    total restarts from zero, so a monitoring bug cannot stop a run.
    """
    nonfinite = {
        name: float(value)
        for name, value in diagnostic_totals.items()
        if not math.isfinite(float(value))
    }
    nonfinite_losses = {name: value for name, value in nonfinite.items() if "loss" in name}
    if nonfinite_losses:
        raise FloatingPointError(
            f"Non-finite training losses by epoch={epoch + 1} "
            f"batch={batch_idx}: {nonfinite_losses}"
        )
    for name in nonfinite:
        log.warning(
            "Non-finite training metric %s by epoch=%d batch=%d; its running total restarts",
            name, epoch + 1, batch_idx,
        )
        diagnostic_totals[name] = 0.0

def create_dataset_and_sample_weights(
    dataset_cfg : Any,
    obs_horizon: int,
    pred_horizon: int,
    far_future_times: List[int],
    detach_tracking : bool,
) -> Tuple[Dataset, Optional[torch.Tensor]]:
    """Instantiate the training dataset and its optional per-sample weights.

    Every entry of ``dataset_cfg.datasets`` may set ``sample_weight``
    (popped before instantiation). When the entries set it (all or none),
    dataset ``i`` should receive a ``w_i / sum(w)`` share of the samples,
    expressed as the per-sample weight ``w_i / len(dataset_i)`` over the
    ``CombinedBatch`` index ranges; otherwise the weights are ``None``
    (uniform over samples).
    """
    sample_weights = None
    if hasattr(dataset_cfg, "datasets"):
        member_cfgs = []
        dataset_weights = []
        for cfg in dataset_cfg.datasets:
            cfg = copy.deepcopy(cfg)
            with open_dict(cfg):
                dataset_weights.append(cfg.pop("sample_weight", None))
            member_cfgs.append(cfg)
        num_weighted = sum(w is not None for w in dataset_weights)
        if 0 < num_weighted < len(dataset_weights):
            raise ValueError(
                "Either every dataset entry sets sample_weight or none does; "
                f"got {dataset_weights}"
            )
        datasets = [
            hydra.utils.instantiate(
                cfg,
                obs_horizon=obs_horizon,
                pred_horizon=pred_horizon,
                far_future_times=far_future_times,
                augmentation_config=dataset_cfg.augmentation_config,
                detach_tracking=detach_tracking,
            ) for cfg in member_cfgs
        ]
        dataset = datasets[0] if len(datasets) == 1 else CombinedBatch(datasets)
        if num_weighted > 0 and len(datasets) > 1:
            lengths = [len(d) for d in datasets]
            sample_weights = dataset_sample_weights(lengths, dataset_weights)
            total_weight = float(sum(dataset_weights))
            for i, (length, weight) in enumerate(zip(lengths, dataset_weights)):
                log.info(
                    "Dataset %d: %d samples (%.1f%% of all), sample_weight=%g (%.1f%% of draws)",
                    i, length, 100.0 * length / sum(lengths), weight,
                    100.0 * weight / total_weight,
                )
    else:
        dataset = hydra.utils.instantiate(
            dataset_cfg,
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            far_future_times=far_future_times,
            detach_tracking=detach_tracking,
        )
    dataset = UniEnvAsPyTorchDataset(dataset, include_metadata=False)
    return dataset, sample_weights

def create_dataset(
    dataset_cfg : Any,
    obs_horizon: int,
    pred_horizon: int,
    far_future_times: List[int],
    detach_tracking : bool,
) -> Dataset:
    return create_dataset_and_sample_weights(
        dataset_cfg,
        obs_horizon=obs_horizon,
        pred_horizon=pred_horizon,
        far_future_times=far_future_times,
        detach_tracking=detach_tracking,
    )[0]

@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    # The job's CPU set, before the distributed setup narrows this process to
    # its GPU's NUMA node (on a node whose GPUs sit mostly on one socket, that
    # crowds several ranks and their workers onto the same cores).
    job_cpus = os.sched_getaffinity(0)

    # Initialize accelerator with configuration
    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.accelerate.get("gradient_accumulation_steps", 1),
        mixed_precision=cfg.accelerate.get("mixed_precision", None),
        cpu=cfg.accelerate.get("cpu", False),
        kwargs_handlers=[
            # Add DistributedDataParallelKwargs(find_unused_parameters=True) here
            # if some parameters receive no gradient in a step.
        ]
    )
    
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    log.info("Starting UMA training...")
    
    if accelerator.is_main_process:
        resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
        log.info(f"Configuration:\n{redact_sensitive_config(resolved_cfg)}")
    
    # Set random seeds: offset by the process index, so every rank draws its own
    # dataloader worker seeds (augmentation) and flow-matching noise.
    set_seed(cfg.seed, device_specific=True)
    log.info("Process %d: torch seed %d", accelerator.process_index, torch.initial_seed())
    
    log.info(f"Using device: {accelerator.device}")
    log.info(f"Number of processes: {accelerator.num_processes}")
    log.info(f"Mixed precision: {accelerator.mixed_precision}")
    if accelerator.is_main_process:
        log.info(f"Process {accelerator.process_index} is the main process")
    
    # Initialize wandb (only on main process)
    if cfg.wandb.mode != "disabled" and accelerator.is_main_process:
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.name or f"{cfg.experiment_name}_{cfg.seed}",
            config=OmegaConf.to_container(cfg, resolve=True),
            mode=cfg.wandb.mode,
            job_type="train",
        )
    
    # Create datasets and dataloaders
    log.info("Creating dataset...")
    train_dataset, sample_weights = create_dataset_and_sample_weights(
        cfg.dataset,
        obs_horizon=cfg.model.actor_config.obs_horizon,
        pred_horizon=cfg.model.actor_config.pred_horizon,
        far_future_times=cfg.model.actor.additional_times,
        detach_tracking=cfg.model.actor.detach_tracking,
    )
    
    # Weighted sampling: same seed on every rank (Accelerate shards one shared
    # index sequence), reseeded per epoch via set_epoch in the training loop.
    train_sampler = None
    if sample_weights is not None:
        train_sampler = DatasetWeightedRandomSampler(
            sample_weights,
            num_samples=cfg.dataloader.get("samples_per_epoch", None) or len(train_dataset),
            seed=cfg.seed,
        )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.dataloader.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        # A smaller last batch makes the compiled forward recompile with a dynamic batch size, which fails in
        # dynamo ("sources must not be empty for symbol ..."); the weighted sampler's epochs are whole batches anyway
        drop_last=True,
        num_workers=cfg.dataloader.num_workers,
        pin_memory=cfg.dataloader.pin_memory,
        persistent_workers=(
            cfg.dataloader.persistent_workers
            and cfg.dataloader.num_workers > 0
        ),
        collate_fn=lambda lst_result: lst_result,
        worker_init_fn=functools.partial(_dataloader_worker_init, int(cfg.dataloader.get("worker_nice", 0))),
    )
    
    log.info(f"Training dataset size: {len(train_dataset)}")
    
    # Create model
    log.info("Creating model...")
    grad_accum_steps = max(1, int(cfg.accelerate.get("gradient_accumulation_steps", 1)))
    (
        expected_prepared_batches_per_rank,
        scheduler_steps_per_epoch,
        num_training_steps,
    ) = compute_accelerated_scheduler_steps(
        num_batches=len(train_loader),
        num_epochs=cfg.num_epochs,
        gradient_accumulation_steps=grad_accum_steps,
        num_processes=accelerator.num_processes,
        split_batches=accelerator.split_batches,
    )
    log.info(
        "Scheduler plan: source_batches_per_epoch=%d, prepared_batches_per_rank=%d, "
        "gradient_accumulation_steps=%d, processes=%d, split_batches=%s, "
        "scheduler_steps_per_epoch=%d, total_scheduler_steps=%d",
        len(train_loader),
        expected_prepared_batches_per_rank,
        grad_accum_steps,
        accelerator.num_processes,
        accelerator.split_batches,
        scheduler_steps_per_epoch,
        num_training_steps,
    )
    # Warmup is configured in optimizer steps; the scheduler counts in the same
    # (per-process multiplied) scheduler steps as num_training_steps.
    num_warmup_steps = int(cfg.get("lr_warmup_steps", 1000)) * (
        scheduler_steps_per_epoch // max(1, math.ceil(expected_prepared_batches_per_rank / grad_accum_steps))
    )
    model : UMAActor = hydra.utils.instantiate(
        cfg.model.actor, num_training_steps=num_training_steps, num_warmup_steps=num_warmup_steps
    )
    log.info(f"Model created with {sum(p.numel() for p in model.nets['feature_extractor'].parameters() if p.requires_grad)} trainable parameters")
    if cfg.get("compile_forward", False):
        # The policy calls feature_extractor.forward(...) directly (Module.compile() would be bypassed);
        # compiling the bound method roughly halves the kernel launches of a step. DDP wraps the module
        # afterwards and calls this compiled forward.
        feature_extractor = model.nets["feature_extractor"]
        feature_extractor.forward = torch.compile(feature_extractor.forward)
        log.info("Compiled feature_extractor.forward with torch.compile (first steps include compilation)")
    # A published checkpoint may contain model weights without the companion
    # Accelerate optimizer/scheduler directory. Fine-tuning needs those weights
    # but must initialize a fresh optimizer and scheduler for this run.
    actor_init_path = cfg.checkpoint.get("actor_init_path", None)
    if actor_init_path:
        # A released checkpoint's name (downloaded from Hugging Face on first use) or a local file.
        actor_init_path = resolve_checkpoint(actor_init_path)
        init_state = torch.load(actor_init_path, map_location="cpu", weights_only=True)
        if "nets" not in init_state:
            raise KeyError(f"Initialization checkpoint has no nets state: {actor_init_path}")
        source_feature_state = init_state["nets"].get("feature_extractor", {})
        has_legacy_motion_head = any(
            key.startswith("motion_readout_head.")
            for key in source_feature_state
        )
        has_v2_motion_head = any(
            key.startswith("motion_readout_v2.")
            for key in source_feature_state
        )
        if has_legacy_motion_head and not has_v2_motion_head:
            log.warning(
                "Initialization checkpoint contains the legacy flattened "
                "motion readout. Loading all compatible policy weights while "
                "leaving motion_readout_v2 safely reinitialized."
            )
        # Skip what the new network does not take as is: excluded name patterns (checkpoint.actor_init_exclude)
        # and tensors whose shape differs from the current network (e.g. an input layer of a different width).
        exclude = list(cfg.checkpoint.get("actor_init_exclude", None) or [])
        init_nets = {}
        for net_name, net_state in init_state["nets"].items():
            target = model.nets[net_name].state_dict() if net_name in model.nets else {}
            kept, skipped = {}, []
            for key, value in net_state.items():
                bare = key[len("_orig_mod."):] if key.startswith("_orig_mod.") else key
                if any(pattern in bare for pattern in exclude):
                    skipped.append(f"{bare} (excluded)")
                elif bare in target and tuple(target[bare].shape) != tuple(value.shape):
                    skipped.append(f"{bare} {tuple(value.shape)} -> {tuple(target[bare].shape)}")
                else:
                    kept[key] = value
            init_nets[net_name] = kept
            if skipped:
                log.info("Warm start of %s: %d tensors kept, %d left at their new initialization: %s",
                         net_name, len(kept), len(skipped), "; ".join(skipped[:40]))
        model.load_state_dict({"nets": init_nets})
        del init_state
        log.info(f"Initialized network weights from {actor_init_path}; optimizer and scheduler are fresh")

    (train_loader, ) = model.prepare_accelerate(
        train_loader, 
        accelerator=accelerator
    )
    if len(train_loader) != expected_prepared_batches_per_rank:
        raise RuntimeError(
            "Prepared dataloader length does not match the scheduler plan: "
            f"expected {expected_prepared_batches_per_rank}, got {len(train_loader)}"
        )
    
    # Create checkpointer with Hydra's output directory or specified path
    checkpoint_dir = Path(cfg.checkpoint.actor_save_path)
    checkpointer = ActorCheckPointer(
        save_path=checkpoint_dir,
        prefix=cfg.checkpoint.get("prefix", "epoch_"),
        format=".pt"
    )
    config_path = checkpoint_dir / "config.yaml"
    config_saved = config_path.exists()

    def save_config_once() -> None:
        nonlocal config_saved
        if config_saved:
            return
        OmegaConf.save(cfg, config_path, resolve=True)
        config_saved = True

    accelerator.wait_for_everyone()
    
    # Load checkpoint based on actor_load_step_i parameter
    start_epoch = 0
    last_completed_epoch = -1
    if cfg.checkpoint.actor_load_step_i is not None:
        if cfg.checkpoint.actor_load_step_i < 0:
            # Load latest checkpoint
            step, loaded_model = checkpointer.try_load_latest_checkpoint(
                model,
                accelerator=accelerator
            )
            if step is not None:
                log.info(f"Loaded latest checkpoint from step {step}")
                last_completed_epoch = step
                start_epoch = step + 1
            else:
                log.info("No checkpoint found, starting from scratch")
        else:
            # Load specific checkpoint step
            loaded_model = checkpointer.try_load_checkpoint_at_step(
                model,
                step=cfg.checkpoint.actor_load_step_i,
                accelerator=accelerator
            )
            if loaded_model is not None:
                log.info(f"Loaded checkpoint from step {cfg.checkpoint.actor_load_step_i}")
                last_completed_epoch = cfg.checkpoint.actor_load_step_i
                start_epoch = cfg.checkpoint.actor_load_step_i + 1
            else:
                log.info(f"No checkpoint found at step {cfg.checkpoint.actor_load_step_i}, starting from scratch")
    else:
        log.info("Checkpoint loading disabled, starting from scratch")
    
    # Restore the job's CPU set (the dataloader workers, forked when an epoch's
    # iteration starts, inherit it).
    if os.sched_getaffinity(0) != job_cpus:
        log.info(
            "Process %d: restoring the job's %d CPUs (CPU affinity had been narrowed to %d)",
            accelerator.process_index, len(job_cpus), len(os.sched_getaffinity(0)),
        )
        os.sched_setaffinity(0, job_cpus)

    # Training loop
    torch.set_anomaly_enabled(cfg.debug_gradient)
    for epoch in range(start_epoch, cfg.num_epochs):
        last_completed_epoch = epoch
        if accelerator.is_main_process:
            log.info(f"Epoch {epoch+1}/{cfg.num_epochs}")
        
        # Training
        if train_sampler is not None:
            # Also on resume: the sampler draws this epoch's sequence.
            train_loader.set_epoch(epoch)
        train_loss = train_epoch(model, train_loader, accelerator, cfg, epoch)
        if accelerator.is_main_process:
            log.info(f"Train loss: {train_loss:.4f}")

        expected_scheduler_step = (epoch + 1) * scheduler_steps_per_epoch
        scheduler_state = model.lr_scheduler.state_dict()
        actual_scheduler_step = int(scheduler_state["last_epoch"])
        if actual_scheduler_step != expected_scheduler_step:
            raise RuntimeError(
                "Scheduler step mismatch after epoch "
                f"{epoch}: expected {expected_scheduler_step}, got {actual_scheduler_step}"
            )
        if accelerator.is_main_process:
            current_lrs = [group["lr"] for group in model.optimizer.param_groups]
            log.info(
                "Scheduler validation: epoch=%d step=%d/%d learning_rates=%s",
                epoch,
                actual_scheduler_step,
                num_training_steps,
                current_lrs,
            )
        
        # Save checkpoint (only on main process)
        if accelerator.is_main_process and (epoch + 1) % cfg.checkpoint.save_interval == 0:
            log.info(f"Saving checkpoint at epoch {epoch}")
            checkpointer.save_checkpoint_at_step(model, epoch, accelerator=accelerator)
            save_config_once()
            
            # Clean up old checkpoints if specified
            if cfg.checkpoint.get("keep_last_n") is not None:
                steps = checkpointer.list_checkpoint_steps()
                if len(steps) > cfg.checkpoint.keep_last_n:
                    for old_step in steps[:-cfg.checkpoint.keep_last_n]:
                        checkpointer.remove_checkpoint_at_step(old_step)
                        log.info(f"Removed old checkpoint at step {old_step}")
        
        # Log epoch metrics (only on main process)
        if accelerator.is_main_process and wandb.run:
            wandb.log({
                "train/epoch": epoch + 1,
                "train/epoch_loss": train_loss,
            })
    
    # Save final checkpoint (only on main process)
    if accelerator.is_main_process:
        if last_completed_epoch >= 0:
            log.info(f"Saving final checkpoint at epoch {last_completed_epoch}")
            checkpointer.save_checkpoint_at_step(model, last_completed_epoch, accelerator=accelerator)
            save_config_once()
        log.info("Training completed!")
        
        # Save to wandb if enabled
        if wandb.run:
            wandb.finish()

if __name__ == "__main__":
    main()
