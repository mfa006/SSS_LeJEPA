"""Self-supervised LeJEPA adaptation on unlabeled SSS image data."""

import argparse
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from lejepa.multivariate import SlicingUnivariateTest
from lejepa.univariate import EppsPulley
from sss_probe.backbones import load_trainable_backbone
from sss_probe.config import SUPPORTED_BACKBONES
from sss_probe.dataset import SSSPretrainDataset
from scripts.train_lejepa import (
    ProjectionHead,
    _checkpoint_state,
    _resolve_device,
    _restore_rng_state,
    _scheduler,
    _seed_everything,
    _weight_sha256,
    compute_lejepa_losses,
    extract_global_embedding,
)


LOGGER = logging.getLogger("pretrain_lejepa")


def _checkpoint_stem(
    config: Mapping[str, Any], base_weights_sha256: str
) -> str:
    model_config = config["model"]
    data_config = config["data"]
    projector_config = config["projector"]
    training_config = config["training"]
    checkpoint_config = config.get("checkpoint", {})
    custom_name = re.sub(
        r"[^A-Za-z0-9._-]+",
        "-",
        str(checkpoint_config.get("customized_name", "sss")),
    ).strip("._-")[:40]
    if not custom_name:
        raise ValueError("checkpoint.customized_name must contain a usable name")

    split_ids = data_config.get("resolved_split_ids", {})
    split_digest = hashlib.sha256(
        json.dumps(split_ids, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    fingerprint_config = {
        "model": model_config,
        "data": {
            key: value
            for key, value in data_config.items()
            if key not in {"root", "resolved_split_ids"}
        },
        "split_ids_sha256": split_digest,
        "projector": projector_config,
        "training": training_config,
        "base_weights_sha256": base_weights_sha256,
    }
    config_fingerprint = hashlib.sha256(
        json.dumps(
            fingerprint_config,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:10]

    height, width = data_config.get("target_size", (224, 224))
    crop_min, crop_max = data_config.get("crop_scale", (0.6, 1.0))
    train_fraction = data_config.get("train_fraction", 0.9)
    validation_fraction = data_config.get("validation_fraction", 0.1)
    configured_world_size = int(training_config.get("world_size", 1))
    configured_global_batch = int(data_config.get("batch_size", 32))
    configured_rank_batch = (
        configured_global_batch // configured_world_size
        if configured_world_size > 1
        else configured_global_batch
    )
    early_stopping_config = training_config.get("early_stopping", {})
    parts = [
        model_config["name"],
        custom_name,
        f"img{height}x{width}",
        f"ch{data_config.get('input_channels', 3)}",
        f"npz-{data_config.get('npz_key', 'image')}",
        f"prep-{data_config.get('preprocessing', 'imagenet')}",
        f"cs{int(data_config.get('enable_contrast_stretch', True))}-"
        f"{data_config.get('p_low', 0.01):g}-"
        f"{data_config.get('p_high', 0.99):g}",
        f"crop{crop_min:g}-{crop_max:g}",
        f"split{train_fraction:g}-{validation_fraction:g}-s"
        f"{data_config.get('split_seed', 42)}",
        f"bs{configured_rank_batch}",
        f"world{configured_world_size}",
        f"gbs{configured_rank_batch * configured_world_size}",
        f"nw{data_config.get('num_workers', 0)}",
        f"proj{projector_config.get('hidden_dim', 2048)}x"
        f"{projector_config.get('hidden_layers', 2)}x"
        f"{projector_config.get('output_dim', 128)}",
        f"lr{training_config.get('learning_rate', 1e-5):g}",
        f"wd{training_config.get('weight_decay', 0.05):g}",
        f"sig{training_config.get('lambda_sigreg', 0.02):g}",
        f"slices{training_config.get('num_slices', 256)}",
        f"warm{training_config.get('warmup_epochs', 5)}",
        f"minlr{training_config.get('min_lr_ratio', 0.001):g}",
        f"ep{training_config.get('epochs', 100)}",
        f"seed{training_config.get('seed', 42)}",
        f"log{training_config.get('log_every_steps', 10)}",
        f"dev{training_config.get('device', 'cuda')}",
        f"bf16{int(training_config.get('use_bfloat16', True))}",
        f"base{base_weights_sha256[:8]}",
        f"cfg{config_fingerprint}",
    ]
    if early_stopping_config.get("enabled", False):
        parts.insert(
            2,
            f"es-p{early_stopping_config.get('patience', 20)}"
            f"-d{early_stopping_config.get('min_delta', 0.0001):g}"
            f"-min{early_stopping_config.get('min_epochs', 1)}",
        )
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", "_".join(parts))
    periodic_suffix = (
        f"_epoch-{int(training_config.get('epochs', 100)):04d}.pt"
    )
    max_stem_length = 255 - len(periodic_suffix)
    if len(stem) > max_stem_length:
        fingerprint_suffix = f"_cfg{config_fingerprint}"
        stem = (
            stem[: max_stem_length - len(fingerprint_suffix)]
            + fingerprint_suffix
        )
    return stem


def _wandb_artifact_name(config: Mapping[str, Any], run_id: str) -> str:
    checkpoint_config = config.get("checkpoint", {})
    custom_name = re.sub(
        r"[^A-Za-z0-9._-]+",
        "-",
        str(checkpoint_config.get("customized_name", "sss")),
    ).strip("._-")[:40]
    return (
        f"{config['model']['name']}-{custom_name or 'sss'}-{run_id}"
    )[:128]


def _validate_resume_config(
    saved_config: Mapping[str, Any], current_config: Mapping[str, Any]
) -> None:
    changed_sections = [
        section
        for section in ("model", "data", "projector", "training")
        if saved_config.get(section) != current_config.get(section)
    ]
    saved_custom_name = saved_config.get("checkpoint", {}).get(
        "customized_name", "sss"
    )
    current_custom_name = current_config.get("checkpoint", {}).get(
        "customized_name", "sss"
    )
    if saved_custom_name != current_custom_name:
        changed_sections.append("checkpoint.customized_name")
    if changed_sections:
        raise ValueError(
            "Resume configuration differs from the checkpoint in: "
            + ", ".join(changed_sections)
            + ". Use the saved configuration to resume this run."
        )


def _early_stopping_settings(training_config: Mapping[str, Any]) -> Dict[str, Any]:
    config = training_config.get("early_stopping", {})
    if not isinstance(config, Mapping):
        raise ValueError("training.early_stopping must be a mapping")

    enabled = config.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("training.early_stopping.enabled must be a boolean")

    patience = config.get("patience", 20)
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
        raise ValueError("training.early_stopping.patience must be a positive integer")

    min_delta_value = config.get("min_delta", 0.0001)
    if isinstance(min_delta_value, bool):
        raise ValueError("training.early_stopping.min_delta must be non-negative")
    try:
        min_delta = float(min_delta_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "training.early_stopping.min_delta must be non-negative"
        ) from exc
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("training.early_stopping.min_delta must be non-negative")

    min_epochs = config.get("min_epochs", 1)
    epochs = training_config.get("epochs", 0)
    if (
        isinstance(min_epochs, bool)
        or not isinstance(min_epochs, int)
        or min_epochs < 1
        or min_epochs > epochs
    ):
        raise ValueError(
            "training.early_stopping.min_epochs must be between 1 and training.epochs"
        )

    return {
        "enabled": enabled,
        "patience": patience,
        "min_delta": min_delta,
        "min_epochs": min_epochs,
    }


def _update_early_stopping_state(
    val_loss: float,
    best_loss: float,
    epochs_without_improvement: int,
    min_delta: float,
    patience: int,
    epoch_number: int,
    min_epochs: int,
):
    if val_loss < best_loss - min_delta:
        best_loss = val_loss
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
    should_stop = (
        epoch_number >= min_epochs
        and epochs_without_improvement >= patience
    )
    return best_loss, epochs_without_improvement, should_stop


def _broadcast_early_stopping_state(
    state: Optional[Tuple[float, int, bool]],
    world_size: int,
) -> Tuple[float, int, bool]:
    payload = [state]
    if world_size > 1:
        dist.broadcast_object_list(payload, src=0)
    received_state = payload[0]
    if not isinstance(received_state, (list, tuple)) or len(received_state) != 3:
        raise RuntimeError("Invalid distributed early-stopping state")
    best_loss, bad_epochs, should_stop = received_state
    return float(best_loss), int(bad_epochs), bool(should_stop)


def _atomic_torch_save(state: Mapping[str, Any], path: Path) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=".checkpoint-",
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _unwrap_distributed(module: nn.Module) -> nn.Module:
    if isinstance(module, DistributedDataParallel):
        return module.module
    return module


def _capture_rank_rng_state(device: torch.device) -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _gather_rank_rng_states(device: torch.device) -> list:
    state = _capture_rank_rng_state(device)
    if not dist.is_available() or not dist.is_initialized():
        return [state]
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, state)
    return states


def _restore_rank_rng_state(
    checkpoint: Mapping[str, Any], rank: int, device: torch.device
) -> None:
    rank_states = checkpoint.get("rng_states_by_rank")
    if not isinstance(rank_states, list) or rank >= len(rank_states):
        _restore_rng_state(checkpoint)
        return
    state = rank_states[rank]
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device=device)


def _mean_epoch_metrics(
    totals: np.ndarray, batches: int, device: torch.device
) -> np.ndarray:
    values = torch.tensor(
        [*totals.tolist(), batches],
        dtype=torch.float64,
        device=device,
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    total_batches = int(values[3].item())
    if total_batches == 0:
        raise ValueError("No distributed batches were processed")
    return (values[:3] / total_batches).cpu().numpy()


class PretrainTrainer:
    """Train and checkpoint a LeJEPA encoder using unlabeled image views."""

    def __init__(
        self,
        encoder: nn.Module,
        projector: nn.Module,
        sigreg: nn.Module,
        model_spec,
        config: Mapping[str, Any],
        device: torch.device,
        base_weights_sha256: str,
    ):
        self.encoder = encoder.to(device)
        self.projector = projector.to(device)
        self.sigreg = sigreg.to(device)
        if dist.is_available() and dist.is_initialized():
            if device.type != "cuda" or device.index is None:
                raise ValueError("Distributed pretraining requires a CUDA device per rank")
            self.encoder = DistributedDataParallel(
                self.encoder,
                device_ids=[device.index],
                output_device=device.index,
            )
            self.projector = DistributedDataParallel(
                self.projector,
                device_ids=[device.index],
                output_device=device.index,
            )
        self.model_spec = model_spec
        self.config = dict(config)
        self.device = device
        self.base_weights_sha256 = base_weights_sha256
        self.rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.world_size = (
            dist.get_world_size()
            if dist.is_available() and dist.is_initialized()
            else 1
        )

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
    ) -> Path:
        training_config = self.config["training"]
        checkpoint_config = self.config["checkpoint"]
        wandb_config = self.config.get("wandb", {})
        early_stopping = _early_stopping_settings(training_config)
        checkpoint_stem = _checkpoint_stem(self.config, self.base_weights_sha256)
        is_main_process = self.rank == 0
        best_checkpoint_path = None
        latest_checkpoint_path = None
        encoder_checkpoint_path = None
        epochs = training_config["epochs"]
        steps_per_epoch = len(train_loader)
        if steps_per_epoch == 0:
            raise ValueError("Training loader produced no batches")
        if len(validation_loader) == 0:
            raise ValueError("Validation loader produced no batches")

        optimizer = torch.optim.AdamW(
            list(self.encoder.parameters()) + list(self.projector.parameters()),
            lr=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
        )
        scheduler = _scheduler(
            optimizer,
            warmup_steps=steps_per_epoch * training_config.get("warmup_epochs", 0),
            total_steps=steps_per_epoch * epochs,
            min_lr_ratio=training_config.get("min_lr_ratio", 0.001),
        )

        resume_path = checkpoint_config.get("resume")
        resume_checkpoint = None
        if resume_path:
            resume_path = Path(resume_path)
            if not resume_path.is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
            load_kwargs = {"map_location": "cpu"}
            if "weights_only" in inspect.signature(torch.load).parameters:
                load_kwargs["weights_only"] = False
            resume_checkpoint = torch.load(resume_path, **load_kwargs)
            saved_config = resume_checkpoint.get("config")
            if not isinstance(saved_config, Mapping):
                raise ValueError("Resume checkpoint does not contain its training config")
            _validate_resume_config(saved_config, self.config)
            if (
                resume_checkpoint.get("base_weights_sha256")
                != self.base_weights_sha256
            ):
                raise ValueError(
                    "Resume checkpoint base weights do not match the loaded backbone"
                )
            _unwrap_distributed(self.encoder).load_state_dict(
                resume_checkpoint["encoder_state_dict"]
            )
            _unwrap_distributed(self.projector).load_state_dict(
                resume_checkpoint["projector_state_dict"]
            )
            self.sigreg.load_state_dict(resume_checkpoint["sigreg_state_dict"])
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
            _restore_rank_rng_state(resume_checkpoint, self.rank, self.device)

        wandb_module = None
        run = None
        if is_main_process and wandb_config.get("enabled", True):
            import wandb as wandb_module

        wandb_run_id = (
            resume_checkpoint.get("wandb_run_id")
            if resume_checkpoint is not None
            else (uuid.uuid4().hex[:8] if is_main_process else None)
        )
        if self.world_size > 1:
            run_id_payload = [wandb_run_id]
            dist.broadcast_object_list(run_id_payload, src=0)
            wandb_run_id = run_id_payload[0]

        if wandb_module is not None:
            wandb_config_values = dict(self.config)
            wandb_data_config = dict(wandb_config_values["data"])
            wandb_data_config.pop("resolved_split_ids", None)
            wandb_config_values["data"] = wandb_data_config
            run = wandb_module.init(
                project=wandb_config["project"],
                entity=wandb_config.get("entity"),
                mode=wandb_config.get("mode", "online"),
                name=checkpoint_stem,
                id=wandb_run_id if resume_checkpoint is not None else None,
                resume="allow" if resume_checkpoint is not None else None,
                config={
                    **wandb_config_values,
                    "base_weights_sha256": self.base_weights_sha256,
                    "resolved_device": str(self.device),
                    "effective_batch_size": train_loader.batch_size * self.world_size,
                },
            )
            wandb_run_id = run.id
            run.define_metric("train/epoch")
            for metric_name in (
                "train/epoch_total_loss",
                "train/epoch_invariance",
                "train/epoch_sigreg",
                "validation/total_loss",
                "validation/invariance",
                "validation/sigreg",
                "early_stopping/epochs_without_improvement",
                "early_stopping/triggered",
            ):
                run.define_metric(metric_name, step_metric="train/epoch")
            initial_metrics = {
                "data/train_samples": len(
                    self.config["data"]["resolved_split_ids"]["train"]
                ),
                "data/validation_samples": len(
                    self.config["data"]["resolved_split_ids"]["validation"]
                ),
                "data/split_seed": self.config["data"]["split_seed"],
            }
            data_config = self.config["data"]
            pair_extension = data_config.get("pair_extension")
            data_root = data_config.get("root")
            if pair_extension and data_root:
                pair_extension = str(pair_extension)
                if not pair_extension.startswith("."):
                    pair_extension = f".{pair_extension}"
                previews = []
                for sample_id in data_config["resolved_split_ids"][
                    "validation"
                ][:4]:
                    preview_path = Path(data_root) / f"{sample_id}{pair_extension}"
                    if not preview_path.is_file():
                        raise FileNotFoundError(
                            f"Visualization PNG not found: {preview_path}"
                        )
                    previews.append(
                        wandb_module.Image(str(preview_path), caption=sample_id)
                    )
                if previews:
                    initial_metrics["visualization/validation_png"] = previews
            run.log(initial_metrics, step=0)

        if self.world_size > 1:
            run_id_payload = [
                run.id if is_main_process and run is not None else wandb_run_id
            ]
            dist.broadcast_object_list(run_id_payload, src=0)
            wandb_run_id = run_id_payload[0]

        run_dir = (
            resume_path.parent
            if resume_path
            else Path(checkpoint_config["output_dir"])
            / self.config["model"]["name"]
            / f"{checkpoint_stem}_{wandb_run_id}"
        )
        if is_main_process:
            run_dir.mkdir(parents=True, exist_ok=True)
        best_checkpoint_path = run_dir / f"{checkpoint_stem}_best.pt"
        latest_checkpoint_path = run_dir / f"{checkpoint_stem}_latest.pt"
        encoder_checkpoint_path = run_dir / f"{checkpoint_stem}_encoder.pt"
        if is_main_process:
            with (run_dir / "pretrain.yaml").open("w", encoding="utf-8") as file:
                yaml.safe_dump(self.config, file, sort_keys=False)
        if self.world_size > 1:
            dist.barrier(device_ids=[self.device.index])

        use_bfloat16 = (
            training_config.get("use_bfloat16", True)
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        start_epoch = (
            int(resume_checkpoint["epoch"]) if resume_checkpoint is not None else 0
        )
        global_step = (
            int(resume_checkpoint["global_step"])
            if resume_checkpoint is not None
            else 0
        )
        best_val_loss = (
            float(resume_checkpoint.get("best_val_loss", float("inf")))
            if resume_checkpoint is not None
            else float("inf")
        )
        early_stopping_best_loss = (
            float(
                resume_checkpoint.get(
                    "early_stopping_best_loss", best_val_loss
                )
            )
            if resume_checkpoint is not None
            else float("inf")
        )
        early_stopping_bad_epochs = (
            int(resume_checkpoint.get("early_stopping_bad_epochs", 0))
            if resume_checkpoint is not None
            else 0
        )

        try:
            for epoch_index in range(start_epoch, epochs):
                epoch_number = epoch_index + 1
                train_sampler = getattr(train_loader, "sampler", None)
                if isinstance(train_sampler, DistributedSampler):
                    train_sampler.set_epoch(epoch_index)
                self.encoder.eval()
                self.projector.train()
                train_totals = np.zeros(3, dtype=np.float64)
                train_batches = 0

                for batch in train_loader:
                    views = batch["views"].to(self.device, non_blocking=True)
                    if views.ndim != 5 or views.shape[1] != 2:
                        raise ValueError(
                            "Pretraining batches must contain views shaped "
                            "[batch, 2, channels, height, width]"
                        )
                    batch_size = views.shape[0]
                    if batch_size < 2:
                        continue
                    flat_views = views.permute(1, 0, 2, 3, 4).flatten(0, 1)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(
                        device_type=self.device.type,
                        dtype=torch.bfloat16,
                        enabled=use_bfloat16,
                    ):
                        embeddings = extract_global_embedding(self.encoder(flat_views))
                        if embeddings.shape[-1] != self.model_spec.feature_dim:
                            raise RuntimeError(
                                f"Expected embedding width {self.model_spec.feature_dim}, "
                                f"got {embeddings.shape[-1]}"
                            )
                        projected = self.projector(embeddings).reshape(
                            2, batch_size, -1
                        )
                    losses = compute_lejepa_losses(
                        projected,
                        self.sigreg,
                        training_config["lambda_sigreg"],
                    )
                    total_loss = losses[0]
                    if not torch.isfinite(total_loss):
                        raise FloatingPointError(
                            f"Non-finite training loss at step {global_step}"
                        )
                    total_loss.backward()
                    optimizer.step()
                    scheduler.step()

                    train_totals += torch.stack(
                        [value.detach() for value in losses]
                    ).cpu().numpy()
                    train_batches += 1
                    global_step += 1
                    if run is not None and (
                        global_step % training_config.get("log_every_steps", 10) == 0
                    ):
                        run.log(
                            {
                                "train/total_loss": float(losses[0].detach()),
                                "train/invariance": float(losses[1].detach()),
                                "train/sigreg": float(losses[2].detach()),
                                "train/learning_rate": optimizer.param_groups[0]["lr"],
                                "train/epoch": epoch_number,
                            },
                            step=global_step,
                        )

                if train_batches == 0:
                    raise ValueError(
                        "Training loader produced no batches with at least two samples"
                    )
                train_means = _mean_epoch_metrics(
                    train_totals, train_batches, self.device
                )

                self.encoder.eval()
                self.projector.eval()
                val_totals = np.zeros(3, dtype=np.float64)
                val_batches = 0
                with torch.no_grad():
                    for batch in validation_loader:
                        views = batch["views"].to(self.device, non_blocking=True)
                        if views.ndim != 5 or views.shape[1] != 2:
                            raise ValueError(
                                "Validation batches must contain views shaped "
                                "[batch, 2, channels, height, width]"
                            )
                        batch_size = views.shape[0]
                        if batch_size < 2:
                            continue
                        flat_views = views.permute(1, 0, 2, 3, 4).flatten(0, 1)
                        with torch.autocast(
                            device_type=self.device.type,
                            dtype=torch.bfloat16,
                            enabled=use_bfloat16,
                        ):
                            embeddings = extract_global_embedding(
                                self.encoder(flat_views)
                            )
                            projected = self.projector(embeddings).reshape(
                                2, batch_size, -1
                            )
                        losses = compute_lejepa_losses(
                            projected,
                            self.sigreg,
                            training_config["lambda_sigreg"],
                        )
                        val_totals += torch.stack(
                            [value.detach() for value in losses]
                        ).cpu().numpy()
                        val_batches += 1

                if val_batches == 0:
                    raise ValueError(
                        "Validation loader produced no batches with at least two samples"
                    )
                val_means = _mean_epoch_metrics(
                    val_totals, val_batches, self.device
                )
                val_loss = float(val_means[0])
                if not math.isfinite(val_loss):
                    raise FloatingPointError(
                        f"Non-finite validation loss at epoch {epoch_number}"
                    )

                early_stop_state = None
                if is_main_process:
                    if early_stopping["enabled"]:
                        early_stop_state = _update_early_stopping_state(
                            val_loss,
                            early_stopping_best_loss,
                            early_stopping_bad_epochs,
                            early_stopping["min_delta"],
                            early_stopping["patience"],
                            epoch_number,
                            early_stopping["min_epochs"],
                        )
                    else:
                        early_stop_state = (
                            early_stopping_best_loss,
                            early_stopping_bad_epochs,
                            False,
                        )
                (
                    early_stopping_best_loss,
                    early_stopping_bad_epochs,
                    should_stop,
                ) = _broadcast_early_stopping_state(
                    early_stop_state,
                    self.world_size,
                )

                rng_states_by_rank = _gather_rank_rng_states(self.device)
                if is_main_process:
                    LOGGER.info(
                        "epoch=%d/%d train_loss=%.6f train_invariance=%.6f "
                        "train_sigreg=%.6f val_loss=%.6f val_invariance=%.6f "
                        "val_sigreg=%.6f",
                        epoch_number,
                        epochs,
                        train_means[0],
                        train_means[1],
                        train_means[2],
                        val_means[0],
                        val_means[1],
                        val_means[2],
                    )
                if run is not None:
                    epoch_metrics = {
                        "epoch": epoch_number,
                        "train/epoch": epoch_number,
                        "train/epoch_total_loss": float(train_means[0]),
                        "train/epoch_invariance": float(train_means[1]),
                        "train/epoch_sigreg": float(train_means[2]),
                        "validation/total_loss": val_loss,
                        "validation/invariance": float(val_means[1]),
                        "validation/sigreg": float(val_means[2]),
                        "train/learning_rate": optimizer.param_groups[0]["lr"],
                    }
                    if early_stopping["enabled"]:
                        epoch_metrics.update(
                            {
                                "early_stopping/epochs_without_improvement": (
                                    early_stopping_bad_epochs
                                ),
                                "early_stopping/triggered": should_stop,
                            }
                        )
                    run.log(epoch_metrics, step=global_step)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    if is_main_process:
                        best_state = _checkpoint_state(
                            _unwrap_distributed(self.encoder),
                            _unwrap_distributed(self.projector),
                            optimizer,
                            scheduler,
                            self.sigreg,
                            self.config,
                            epoch_number,
                            global_step,
                            best_val_loss,
                            wandb_run_id,
                            self.base_weights_sha256,
                        )
                        best_state["rng_states_by_rank"] = rng_states_by_rank
                        if early_stopping["enabled"]:
                            best_state["early_stopping_best_loss"] = (
                                early_stopping_best_loss
                            )
                            best_state["early_stopping_bad_epochs"] = (
                                early_stopping_bad_epochs
                            )
                            best_state["early_stopping_triggered"] = False
                        _atomic_torch_save(best_state, best_checkpoint_path)
                        _atomic_torch_save(
                            {
                                "encoder_state_dict": _unwrap_distributed(
                                    self.encoder
                                ).state_dict(),
                                "model": self.config["model"],
                                "base_weights_sha256": self.base_weights_sha256,
                                "preprocessing": self.config["data"],
                                "epoch": epoch_number,
                                "best_val_loss": best_val_loss,
                            },
                            encoder_checkpoint_path,
                        )

                if is_main_process:
                    checkpoint_state = _checkpoint_state(
                        _unwrap_distributed(self.encoder),
                        _unwrap_distributed(self.projector),
                        optimizer,
                        scheduler,
                        self.sigreg,
                        self.config,
                        epoch_number,
                        global_step,
                        best_val_loss,
                        wandb_run_id,
                        self.base_weights_sha256,
                    )
                    checkpoint_state["rng_states_by_rank"] = rng_states_by_rank
                    if early_stopping["enabled"]:
                        checkpoint_state["early_stopping_best_loss"] = (
                            early_stopping_best_loss
                        )
                        checkpoint_state["early_stopping_bad_epochs"] = (
                            early_stopping_bad_epochs
                        )
                        checkpoint_state["early_stopping_triggered"] = should_stop
                    _atomic_torch_save(checkpoint_state, latest_checkpoint_path)
                    save_every = checkpoint_config.get("save_every_epochs", 0)
                    if save_every > 0 and epoch_number % save_every == 0:
                        _atomic_torch_save(
                            checkpoint_state,
                            run_dir
                            / f"{checkpoint_stem}_epoch-{epoch_number:04d}.pt",
                        )
                if self.world_size > 1:
                    dist.barrier(device_ids=[self.device.index])
                if should_stop:
                    if is_main_process:
                        LOGGER.info(
                            "Early stopping at epoch %d after %d epochs without "
                            "a validation-loss improvement greater than %.6g",
                            epoch_number,
                            early_stopping_bad_epochs,
                            early_stopping["min_delta"],
                        )
                    break

            if run is not None:
                artifact = wandb_module.Artifact(
                    name=_wandb_artifact_name(self.config, wandb_run_id),
                    type="model",
                    metadata={"base_weights_sha256": self.base_weights_sha256},
                )
                artifact.add_file(str(best_checkpoint_path))
                artifact.add_file(str(latest_checkpoint_path))
                artifact.add_file(str(encoder_checkpoint_path))
                artifact.add_file(str(run_dir / "pretrain.yaml"))
                run.log_artifact(artifact)
        finally:
            if run is not None:
                run.finish()
            if self.world_size > 1:
                dist.barrier(device_ids=[self.device.index])

        return run_dir


def _load_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    training_config = config.get("training")
    if isinstance(training_config, dict) and "learning_rate" in training_config:
        learning_rate = training_config["learning_rate"]
        if isinstance(learning_rate, bool):
            raise ValueError("training.learning_rate must be a positive number")
        try:
            learning_rate = float(learning_rate)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "training.learning_rate must be a positive number"
            ) from exc
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("training.learning_rate must be a positive number")
        training_config["learning_rate"] = learning_rate
    return config


def _read_resume_split(checkpoint_path: str) -> Mapping[str, Any]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    run_config_path = path.parent / "pretrain.yaml"
    if run_config_path.is_file():
        with run_config_path.open("r", encoding="utf-8") as file:
            run_config = yaml.safe_load(file)
        split = (
            run_config.get("data", {}).get("resolved_split_ids")
            if isinstance(run_config, Mapping)
            else None
        )
        if isinstance(split, Mapping):
            return split
    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    checkpoint = torch.load(path, **load_kwargs)
    saved_config = checkpoint.get("config", {})
    split = (
        saved_config.get("data", {}).get("resolved_split_ids")
        if isinstance(saved_config, Mapping)
        else None
    )
    if not isinstance(split, Mapping):
        raise ValueError(
            "Resume checkpoint does not contain a resolved data split; "
            "resume from a checkpoint created by scripts.pretrain_lejepa."
        )
    return split


def _resolve_split_ids(
    sample_ids: list[str],
    data_config: Mapping[str, Any],
    resume_split: Optional[Mapping[str, Any]] = None,
) -> Dict[str, list[str]]:
    all_ids = set(sample_ids)
    if resume_split is not None:
        split_ids = {
            "train": list(resume_split.get("train", [])),
            "validation": list(resume_split.get("validation", [])),
        }
    elif data_config.get("resolved_split_ids") is not None:
        saved_split = data_config["resolved_split_ids"]
        if not isinstance(saved_split, Mapping):
            raise ValueError("data.resolved_split_ids must contain train and validation IDs")
        split_ids = {
            "train": list(saved_split.get("train", [])),
            "validation": list(saved_split.get("validation", [])),
        }
    else:
        train_fraction = float(data_config.get("train_fraction", 0.9))
        validation_fraction = float(data_config.get("validation_fraction", 0.1))
        if (
            not 0 < train_fraction < 1
            or not 0 < validation_fraction < 1
            or not math.isclose(train_fraction + validation_fraction, 1.0)
        ):
            raise ValueError(
                "data.train_fraction and data.validation_fraction must be in (0, 1) "
                "and sum to 1"
            )
        if len(sample_ids) < 4:
            raise ValueError(
                "At least four paired samples are required to create train and "
                "validation splits with at least two samples each"
            )
        train_count = round(len(sample_ids) * train_fraction)
        train_count = min(max(train_count, 2), len(sample_ids) - 2)
        permutation = np.random.default_rng(
            int(data_config.get("split_seed", 42))
        ).permutation(len(sample_ids))
        train_indices = permutation[:train_count]
        validation_indices = permutation[train_count:]
        split_ids = {
            "train": sorted(sample_ids[index] for index in train_indices),
            "validation": sorted(sample_ids[index] for index in validation_indices),
        }

    train_ids = split_ids["train"]
    validation_ids = split_ids["validation"]
    if len(train_ids) != len(set(train_ids)) or len(validation_ids) != len(
        set(validation_ids)
    ):
        raise ValueError("Resolved split contains duplicate sample IDs")
    if set(train_ids) & set(validation_ids):
        raise ValueError("Train and validation splits must not overlap")
    if set(train_ids) | set(validation_ids) != all_ids:
        raise ValueError(
            "Resolved split IDs do not match the current dataset inventory; "
            "the dataset may have changed since the checkpoint was created."
        )
    if len(train_ids) < 2 or len(validation_ids) < 2:
        raise ValueError("Train and validation splits must each contain at least 2 samples")
    return {
        "train": sorted(train_ids),
        "validation": sorted(validation_ids),
    }


def _discover_samples(data_config: Mapping[str, Any]):
    root = Path(data_config["root"]).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Pretraining dataset root not found: {root}")
    image_extension = str(data_config.get("image_extension", ".npz")).lower()
    if not image_extension.startswith("."):
        image_extension = f".{image_extension}"
    sample_paths = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() == image_extension
    )
    if not sample_paths:
        raise FileNotFoundError(
            f"No '{image_extension}' files found directly in dataset root {root}"
        )

    pair_extension = data_config.get("pair_extension", ".png")
    if pair_extension:
        pair_extension = str(pair_extension).lower()
        if not pair_extension.startswith("."):
            pair_extension = f".{pair_extension}"
        paired_ids = {
            path.stem
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() == pair_extension
        }
        sample_ids = {path.stem for path in sample_paths}
        if sample_ids != paired_ids:
            missing_pairs = sorted(sample_ids - paired_ids)
            missing_arrays = sorted(paired_ids - sample_ids)
            raise ValueError(
                f"Image/{pair_extension} filename stems do not match. "
                f"Missing paired images for arrays: {missing_pairs[:10]}; "
                f"missing arrays for paired images: {missing_arrays[:10]}"
            )
    return root, {path.stem: path for path in sample_paths}


def train(config_path: str, world_size_override: Optional[int] = None) -> Path:
    config = _load_config(config_path)
    training_config = config["training"]
    if world_size_override is not None:
        if world_size_override < 1:
            raise ValueError("world_size_override must be positive")
        training_config["world_size"] = world_size_override
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    expected_world_size = training_config.get("world_size")
    if expected_world_size is not None and world_size != int(expected_world_size):
        raise RuntimeError(
            f"Configuration requires {expected_world_size} worker(s), but "
            f"the launcher started {world_size}. Use torchrun with the configured "
            "number of processes."
        )
    if world_size < 1:
        raise RuntimeError(f"Invalid distributed world size: {world_size}")

    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_process_group = False
    try:
        if distributed:
            if not torch.cuda.is_available():
                raise RuntimeError("Distributed LeJEPA pretraining requires CUDA")
            visible_devices = torch.cuda.device_count()
            if visible_devices < 1:
                raise RuntimeError(
                    "Distributed LeJEPA pretraining requires visible CUDA devices; "
                    f"found {visible_devices}."
                )
            if local_rank < 0 or local_rank >= visible_devices:
                raise RuntimeError(
                    "LOCAL_RANK is out of range for visible devices: "
                    f"LOCAL_RANK={local_rank}, visible_devices={visible_devices}."
                )
            if not str(training_config.get("device", "cuda")).startswith("cuda"):
                raise RuntimeError("Distributed LeJEPA pretraining requires device: cuda")
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            initialized_process_group = True
            rank = dist.get_rank()
            launched_world_size = dist.get_world_size()
            if launched_world_size != world_size:
                raise RuntimeError(
                    "torchrun world size does not match configuration: "
                    f"launched={launched_world_size}, configured={world_size}."
                )
            device = _resolve_device(f"cuda:{local_rank}")
        else:
            rank = 0
            device = _resolve_device(training_config.get("device", "auto"))
        return _train_with_config(config, device, rank, world_size)
    finally:
        if initialized_process_group:
            dist.destroy_process_group()


def _train_with_config(
    config: Dict[str, Any],
    device: torch.device,
    rank: int,
    world_size: int,
) -> Path:
    model_config = config["model"]
    data_config = config["data"]
    training_config = config["training"]
    projector_config = config["projector"]

    model_name = model_config["name"]
    if model_name not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from {list(SUPPORTED_BACKBONES)}"
        )
    model_spec = SUPPORTED_BACKBONES[model_name]
    if model_spec.family not in {"vit", "resnet", "convnext"}:
        raise ValueError(
            "SSS pretraining supports LeJEPA ViT, ResNet, and ConvNeXt backbones."
        )
    if data_config.get("input_channels", 3) != 3:
        raise ValueError("SSS pretraining backbones require 3-channel input")
    if "root" not in data_config:
        raise ValueError("data.root must point to the unified pretraining dataset folder")
    if training_config.get("epochs", 0) < 1:
        raise ValueError("training.epochs must be positive")
    if data_config.get("batch_size", 0) < 2:
        raise ValueError("data.batch_size must be at least 2")
    if training_config.get("lambda_sigreg", 0) <= 0 or training_config.get(
        "lambda_sigreg", 0
    ) > 1:
        raise ValueError("training.lambda_sigreg must be in (0, 1]")
    if training_config.get("num_slices", 0) < 1:
        raise ValueError("training.num_slices must be positive")
    if training_config.get("log_every_steps", 0) < 1:
        raise ValueError("training.log_every_steps must be positive")
    _early_stopping_settings(training_config)

    seed = training_config.get("seed", 42)
    _seed_everything(seed + rank)
    data_config["split_seed"] = int(data_config.get("split_seed", seed))
    root, samples_by_id = _discover_samples(data_config)
    resume_split = None
    if config["checkpoint"].get("resume"):
        resume_split = _read_resume_split(config["checkpoint"]["resume"])
    split_ids = _resolve_split_ids(
        list(samples_by_id),
        data_config,
        resume_split=resume_split,
    )
    data_config["resolved_split_ids"] = split_ids
    train_dataset = SSSPretrainDataset(
        data_config,
        str(root),
        training=True,
        image_paths=[samples_by_id[sample_id] for sample_id in split_ids["train"]],
    )
    validation_dataset = SSSPretrainDataset(
        data_config,
        str(root),
        training=False,
        image_paths=[
            samples_by_id[sample_id] for sample_id in split_ids["validation"]
        ],
    )
    if world_size > 1 and (
        len(train_dataset) < 2 * world_size
        or len(validation_dataset) < 2 * world_size
    ):
        raise ValueError(
            "Distributed pretraining requires at least two training and "
            "validation samples per GPU"
        )

    num_workers = data_config.get("num_workers", 0)
    if num_workers < 0:
        raise ValueError("data.num_workers cannot be negative")
    global_batch_size = int(data_config["batch_size"])
    if world_size > 1:
        if global_batch_size < 2 * world_size:
            raise ValueError(
                "data.batch_size must be at least 2 samples per GPU when distributed"
            )
        batch_size = global_batch_size // world_size
        if batch_size < 2:
            raise ValueError(
                "Each GPU must receive a training batch of at least 2 samples"
            )
        if global_batch_size % world_size != 0 and rank == 0:
            LOGGER.warning(
                "data.batch_size=%d is not divisible by world_size=%d; using "
                "per-rank batch_size=%d and effective global batch size=%d",
                global_batch_size,
                world_size,
                batch_size,
                batch_size * world_size,
            )
    else:
        batch_size = min(global_batch_size, len(train_dataset))
    batch_size = min(batch_size, len(train_dataset) // world_size)
    if batch_size < 2:
        raise ValueError("Each GPU must receive a training batch of at least 2 samples")
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(seed),
            drop_last=True,
        )
        if world_size > 1
        else None
    )
    validation_sampler = (
        DistributedSampler(
            validation_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        if world_size > 1
        else None
    )
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        # Restart workers each epoch so checkpointed RNG state reproduces crops on resume.
        "persistent_workers": False,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        drop_last=True,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        sampler=validation_sampler,
        drop_last=False,
        **loader_options,
    )

    # Initialize ranks serially so the first process populates pretrained model caches.
    if world_size > 1 and rank != 0:
        dist.barrier(device_ids=[device.index])
    encoder = load_trainable_backbone(
        model_spec,
        pretrained=model_config.get("pretrained", True),
        revision=model_config.get("revision"),
    ).to(device)
    if world_size > 1 and rank == 0:
        dist.barrier(device_ids=[device.index])
    resolved_revision = model_config.get("revision") or getattr(
        getattr(encoder, "config", None), "_commit_hash", None
    )
    if resolved_revision is not None:
        model_config["resolved_revision"] = resolved_revision
    base_weights_sha256 = _weight_sha256(encoder)
    if world_size > 1:
        weight_hashes = [None] * world_size
        dist.all_gather_object(weight_hashes, base_weights_sha256)
        if len(set(weight_hashes)) != 1:
            raise RuntimeError(
                "Loaded backbone weights differ across distributed workers"
            )

    projector = ProjectionHead(
        input_dim=model_spec.feature_dim,
        hidden_dim=projector_config["hidden_dim"],
        output_dim=projector_config["output_dim"],
        hidden_layers=projector_config["hidden_layers"],
    )
    if world_size > 1:
        projector = nn.SyncBatchNorm.convert_sync_batchnorm(projector)
    sigreg = SlicingUnivariateTest(
        univariate_test=EppsPulley(
            t_max=3.0,
            n_points=17,
            integration="trapezoid",
        ),
        num_slices=training_config["num_slices"],
    )
    trainer = PretrainTrainer(
        encoder=encoder,
        projector=projector,
        sigreg=sigreg,
        model_spec=model_spec,
        config=config,
        device=device,
        base_weights_sha256=base_weights_sha256,
    )
    return trainer.fit(train_loader, validation_loader)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/pretrain_lejepa.yaml",
        help="Path to YAML pretraining configuration",
    )
    parser.add_argument(
        "--world-size",
        type=int,
        help="Override training.world_size to match the selected launcher mode",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = train(args.config, world_size_override=args.world_size)
    if int(os.environ.get("RANK", "0")) == 0:
        LOGGER.info("Pretraining outputs saved to %s", output_dir)


if __name__ == "__main__":
    main()
