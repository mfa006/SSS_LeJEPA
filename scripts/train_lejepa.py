"""Continued self-supervised training for supported vision backbones."""

import argparse
import hashlib
import inspect
import logging
import math
import os
import random
import re
import uuid
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from lejepa.multivariate import SlicingUnivariateTest
from lejepa.univariate import EppsPulley
from sss_probe.backbones import load_trainable_backbone
from sss_probe.config import SUPPORTED_BACKBONES
from sss_probe.dataset import preprocess_sonar_image


LOGGER = logging.getLogger("train_lejepa")


class UnlabeledSonarDataset(Dataset):
    """Loads sonar images only; labels and masks are intentionally unused."""

    def __init__(self, data_config: Mapping[str, Any], split_dir: str):
        image_dir = Path(split_dir) / data_config.get("images_subdir", "images")
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")

        extension = data_config.get("image_extension", ".tiff")
        self.image_paths = sorted(image_dir.glob(f"*{extension}"))
        if not self.image_paths:
            raise FileNotFoundError(f"No '{extension}' images found in {image_dir}")

        self.data_config = data_config

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        _, image = preprocess_sonar_image(
            str(self.image_paths[index]),
            target_size=tuple(self.data_config.get("target_size", (224, 224))),
            enable_contrast_stretch=self.data_config.get(
                "enable_contrast_stretch", True
            ),
            p_low=self.data_config.get("p_low", 0.01),
            p_high=self.data_config.get("p_high", 0.99),
            input_channels=self.data_config.get("input_channels", 3),
            preprocessing=self.data_config.get("preprocessing", "imagenet"),
        )
        return image


class ProjectionHead(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        hidden_layers: int,
    ):
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("projector.hidden_layers must be at least 1")

        layers = []
        current_dim = input_dim
        for _ in range(hidden_layers):
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim, bias=False),
                    nn.BatchNorm1d(hidden_dim),
                    nn.GELU(),
                ]
            )
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, output_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.layers(embeddings)


def extract_global_embedding(outputs: Any) -> torch.Tensor:
    """Get the global embedding from the LeJEPA Hugging Face model output."""
    if isinstance(outputs, Mapping):
        embedding = outputs.get("latent")
        if embedding is None:
            embedding = outputs.get("pooler_output")
        if embedding is None:
            embedding = outputs.get("last_hidden_state")
    else:
        embedding = getattr(outputs, "latent", None)
        if embedding is None:
            embedding = getattr(outputs, "pooler_output", None)
        if embedding is None:
            embedding = getattr(outputs, "last_hidden_state", None)
        if embedding is None and isinstance(outputs, (tuple, list)) and outputs:
            embedding = outputs[0]
        if embedding is None and isinstance(outputs, torch.Tensor):
            embedding = outputs

    if not isinstance(embedding, torch.Tensor):
        raise RuntimeError(
            "The LeJEPA model did not return a tensor global embedding "
            "(expected latent, pooler_output, or last_hidden_state)."
        )
    if embedding.ndim == 3:
        embedding = embedding[:, 0]
    if embedding.ndim != 2:
        raise RuntimeError(
            f"Expected global embeddings shaped [batch, dim], got {tuple(embedding.shape)}"
        )
    return embedding


def compute_lejepa_losses(
    projected_views: torch.Tensor,
    sigreg: nn.Module,
    lambda_sigreg: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute view invariance, SIGReg, and their LeJEPA weighted sum."""
    if projected_views.ndim != 3:
        raise ValueError("projected_views must have shape [views, batch, dim]")
    if not 0.0 <= lambda_sigreg <= 1.0:
        raise ValueError("lambda_sigreg must be between 0 and 1")

    projections = projected_views.float()
    view_mean = projections.mean(dim=0, keepdim=True)
    invariance_loss = (projections - view_mean).square().mean()
    sigreg_loss = sigreg(projections)
    total_loss = (
        (1.0 - lambda_sigreg) * invariance_loss
        + lambda_sigreg * sigreg_loss
    )
    return total_loss, invariance_loss, sigreg_loss


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "cuda" and hasattr(torch.cuda, "get_arch_list"):
        major, minor = torch.cuda.get_device_capability(device)
        architecture = f"sm_{major}{minor}"
        supported_architectures = torch.cuda.get_arch_list()
        if (
            supported_architectures
            and architecture not in supported_architectures
            and f"compute_{major}{minor}" not in supported_architectures
        ):
            raise RuntimeError(
                f"The installed PyTorch build does not support this GPU "
                f"({architecture}); supported architectures: "
                f"{', '.join(supported_architectures)}. Install a PyTorch build "
                "compatible with the GPU before training."
            )
    return device


def _weight_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        tensor_cpu = tensor.detach().cpu().contiguous()
        digest.update(str(tensor_cpu.dtype).encode("utf-8"))
        digest.update(str(tuple(tensor_cpu.shape)).encode("utf-8"))
        if tensor_cpu.dtype == torch.bfloat16:
            tensor_cpu = tensor_cpu.float()
        digest.update(tensor_cpu.numpy().tobytes())
    return digest.hexdigest()


def _run_slug(config: Mapping[str, Any]) -> str:
    model = config["model"]["name"]
    training = config["training"]
    projector = config["projector"]
    parts = [
        model,
        f"lambda-{training['lambda_sigreg']:g}",
        f"proj-{projector['output_dim']}",
        "views-2",
        f"bs-{config['data']['batch_size']}",
        f"lr-{training['learning_rate']:g}",
        f"wd-{training['weight_decay']:g}",
        f"slices-{training['num_slices']}",
        f"epochs-{training['epochs']}",
        f"seed-{training['seed']}",
    ]
    slug = "_".join(parts)
    return re.sub(r"[^A-Za-z0-9._-]+", "-", slug)


def _scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float):
    def scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1, step + 1) / warmup_steps
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def _restore_rng_state(checkpoint: Mapping[str, Any]) -> None:
    rng = checkpoint.get("rng_state")
    if not rng:
        return
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])


def _checkpoint_state(
    encoder: nn.Module,
    projector: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    sigreg: nn.Module,
    config: Mapping[str, Any],
    epoch: int,
    global_step: int,
    best_val_loss: float,
    wandb_run_id: str,
    base_weights_sha256: str,
) -> Dict[str, Any]:
    return {
        "encoder_state_dict": encoder.state_dict(),
        "projector_state_dict": projector.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "sigreg_state_dict": sigreg.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "config": dict(config),
        "wandb_run_id": wandb_run_id,
        "base_weights_sha256": base_weights_sha256,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def train(config_path: str) -> Path:
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")

    model_config = config["model"]
    data_config = config["data"]
    projector_config = config["projector"]
    training_config = config["training"]
    checkpoint_config = config["checkpoint"]
    wandb_config = config["wandb"]

    model_name = model_config["name"]
    if model_name not in SUPPORTED_BACKBONES:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from {list(SUPPORTED_BACKBONES)}"
        )
    model_spec = SUPPORTED_BACKBONES[model_name]
    if model_spec.family not in {"vit", "resnet", "convnext"}:
        raise ValueError(
            "Continued pretraining supports LeJEPA ViT, ResNet, and ConvNeXt backbones."
        )
    if data_config.get("input_channels", 3) != 3:
        raise ValueError("Pretraining backbones require 3-channel input")
    if data_config.get("validation_dir") is None:
        raise ValueError("data.validation_dir must point to a held-out unlabeled split")
    lambda_sigreg = training_config.get("lambda_sigreg", 0.02)
    if not 0.0 < lambda_sigreg <= 1.0:
        raise ValueError(
            "training.lambda_sigreg must be in (0, 1]; with identical views, "
            "lambda_sigreg=0 would produce no learning signal."
        )
    if training_config["epochs"] < 1:
        raise ValueError("training.epochs must be positive")
    if data_config["batch_size"] < 2:
        raise ValueError("data.batch_size must be at least 2 for SIGReg")
    if training_config["num_slices"] < 1:
        raise ValueError("training.num_slices must be positive")
    if training_config["log_every_steps"] < 1:
        raise ValueError("training.log_every_steps must be positive")

    _seed_everything(training_config["seed"])
    device = _resolve_device(training_config.get("device", "auto"))
    train_dataset = UnlabeledSonarDataset(data_config, data_config["train_dir"])
    validation_dataset = UnlabeledSonarDataset(
        data_config, data_config["validation_dir"]
    )
    if len(train_dataset) < 2 or len(validation_dataset) < 2:
        raise ValueError("Train and validation splits must each contain at least 2 images")

    batch_size = min(data_config["batch_size"], len(train_dataset))
    loader_options = {
        "batch_size": batch_size,
        "num_workers": data_config.get("num_workers", 0),
        "pin_memory": device.type == "cuda",
        "persistent_workers": data_config.get("num_workers", 0) > 0,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_options)
    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        drop_last=False,
        **loader_options,
    )
    if len(train_loader) == 0:
        raise ValueError(
            "No training batches were produced; add images or reduce data.batch_size"
        )

    encoder = load_trainable_backbone(
        model_spec,
        pretrained=model_config.get("pretrained", True),
        revision=model_config.get("revision"),
    ).to(device)
    resolved_revision = model_config.get("revision") or getattr(
        getattr(encoder, "config", None),
        "_commit_hash",
        None,
    )
    if resolved_revision is not None:
        model_config["resolved_revision"] = resolved_revision
    base_weights_sha256 = _weight_sha256(encoder)

    projector = ProjectionHead(
        input_dim=model_spec.feature_dim,
        hidden_dim=projector_config["hidden_dim"],
        output_dim=projector_config["output_dim"],
        hidden_layers=projector_config["hidden_layers"],
    ).to(device)

    sigreg = SlicingUnivariateTest(
        univariate_test=EppsPulley(
            t_max=3.0,
            n_points=17,
            integration="trapezoid",
        ),
        num_slices=training_config["num_slices"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(projector.parameters()),
        lr=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
    )
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * training_config["epochs"]
    warmup_steps = steps_per_epoch * training_config["warmup_epochs"]
    scheduler = _scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=training_config["min_lr_ratio"],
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
        encoder.load_state_dict(resume_checkpoint["encoder_state_dict"])
        projector.load_state_dict(resume_checkpoint["projector_state_dict"])
        sigreg.load_state_dict(resume_checkpoint["sigreg_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        _restore_rng_state(resume_checkpoint)

    run = None
    if wandb_config.get("enabled", True):
        import wandb as wandb_module

        run = wandb_module.init(
            project=wandb_config["project"],
            entity=wandb_config.get("entity"),
            mode=wandb_config.get("mode", "online"),
            name=_run_slug(config),
            id=(
                resume_checkpoint.get("wandb_run_id")
                if resume_checkpoint is not None
                else None
            ),
            resume="allow" if resume_checkpoint is not None else None,
            config={
                **config,
                "base_weights_sha256": base_weights_sha256,
                "resolved_device": str(device),
                "effective_batch_size": batch_size,
            },
        )
        wandb_run_id = run.id
    else:
        wandb_run_id = (
            resume_checkpoint.get("wandb_run_id")
            if resume_checkpoint is not None
            else uuid.uuid4().hex[:8]
        )

    if resume_path:
        run_dir = resume_path.parent
    else:
        run_dir = Path(checkpoint_config["output_dir"]) / (
            f"{_run_slug(config)}_{wandb_run_id}"
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "train.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    use_bfloat16 = (
        training_config.get("use_bfloat16", True)
        and device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    if (
        training_config.get("use_bfloat16", True)
        and device.type == "cuda"
        and not use_bfloat16
    ):
        LOGGER.warning("This CUDA device does not support bf16; using float32.")

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    if resume_checkpoint is not None:
        start_epoch = int(resume_checkpoint["epoch"])
        global_step = int(resume_checkpoint["global_step"])
        best_val_loss = float(resume_checkpoint.get("best_val_loss", float("inf")))

    LOGGER.info(
        "Training %s on %d train and %d validation images; device=%s, "
        "base_weights_sha256=%s",
        model_name,
        len(train_dataset),
        len(validation_dataset),
        device,
        base_weights_sha256,
    )
    if run is not None:
        run.log(
            {
                "data/train_images": len(train_dataset),
                "data/validation_images": len(validation_dataset),
                "training/effective_batch_size": batch_size,
            },
            step=global_step,
        )

    try:
        for epoch_index in range(start_epoch, training_config["epochs"]):
            epoch_number = epoch_index + 1
            # Keep identical input views deterministic; eval() does not disable gradients.
            encoder.eval()
            projector.train()
            train_totals = np.zeros(3, dtype=np.float64)
            train_batches = 0

            for images in train_loader:
                if images.shape[0] < 2:
                    continue
                images = images.to(device, non_blocking=True)
                # Augmentation is intentionally disabled: both views are identical.
                views = images.unsqueeze(0).expand(2, -1, -1, -1, -1)
                view_count, current_batch = views.shape[:2]
                flat_views = views.flatten(0, 1)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bfloat16,
                ):
                    outputs = encoder(flat_views)
                    embeddings = extract_global_embedding(outputs)
                    if embeddings.shape[-1] != model_spec.feature_dim:
                        raise RuntimeError(
                            f"Expected embedding width {model_spec.feature_dim}, "
                            f"got {embeddings.shape[-1]}"
                        )
                    projected = projector(embeddings).reshape(
                        view_count, current_batch, -1
                    )

                total_loss, invariance_loss, sigreg_loss = compute_lejepa_losses(
                    projected,
                    sigreg,
                    training_config["lambda_sigreg"],
                )
                if not torch.isfinite(total_loss):
                    raise FloatingPointError(
                        f"Non-finite training loss at step {global_step}"
                    )
                total_loss.backward()
                optimizer.step()
                scheduler.step()

                losses = torch.stack(
                    [total_loss.detach(), invariance_loss.detach(), sigreg_loss.detach()]
                )
                train_totals += losses.cpu().numpy()
                train_batches += 1
                global_step += 1

                if run is not None and global_step % training_config["log_every_steps"] == 0:
                    run.log(
                        {
                            "train/total_loss": float(total_loss.detach()),
                            "train/invariance": float(invariance_loss.detach()),
                            "train/sigreg": float(sigreg_loss.detach()),
                            "train/learning_rate": optimizer.param_groups[0]["lr"],
                            "train/epoch": epoch_number,
                        },
                        step=global_step,
                    )

            if train_batches == 0:
                raise ValueError("No training batches with at least 2 images were processed")
            train_means = train_totals / train_batches

            encoder.eval()
            projector.eval()
            val_totals = np.zeros(3, dtype=np.float64)
            val_batches = 0
            with torch.no_grad():
                for images in validation_loader:
                    if images.shape[0] < 2:
                        continue
                    images = images.to(device, non_blocking=True)
                    views = images.unsqueeze(0).expand(2, -1, -1, -1, -1)
                    view_count, current_batch = views.shape[:2]
                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=use_bfloat16,
                    ):
                        outputs = encoder(views.flatten(0, 1))
                        embeddings = extract_global_embedding(outputs)
                        projected = projector(embeddings).reshape(
                            view_count, current_batch, -1
                        )
                    losses = compute_lejepa_losses(
                        projected,
                        sigreg,
                        training_config["lambda_sigreg"],
                    )
                    val_totals += torch.stack(
                        [value.detach() for value in losses]
                    ).cpu().numpy()
                    val_batches += 1
            if val_batches == 0:
                raise ValueError(
                    "Validation loader produced no batches with at least 2 images"
                )
            val_means = val_totals / val_batches
            val_loss = float(val_means[0])
            learning_rate = optimizer.param_groups[0]["lr"]

            LOGGER.info(
                "epoch=%d/%d train_loss=%.6f train_inv=%.6f train_sigreg=%.6f "
                "val_loss=%.6f val_inv=%.6f val_sigreg=%.6f lr=%.3g",
                epoch_number,
                training_config["epochs"],
                train_means[0],
                train_means[1],
                train_means[2],
                val_means[0],
                val_means[1],
                val_means[2],
                learning_rate,
            )
            if run is not None:
                run.log(
                    {
                        "epoch": epoch_number,
                        "train/epoch_total_loss": float(train_means[0]),
                        "train/epoch_invariance": float(train_means[1]),
                        "train/epoch_sigreg": float(train_means[2]),
                        "validation/total_loss": val_loss,
                        "validation/invariance": float(val_means[1]),
                        "validation/sigreg": float(val_means[2]),
                        "train/learning_rate": learning_rate,
                    },
                    step=global_step,
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    _checkpoint_state(
                        encoder,
                        projector,
                        optimizer,
                        scheduler,
                        sigreg,
                        config,
                        epoch_number,
                        global_step,
                        best_val_loss,
                        wandb_run_id,
                        base_weights_sha256,
                    ),
                    run_dir / "best.pt",
                )

            checkpoint_state = _checkpoint_state(
                encoder,
                projector,
                optimizer,
                scheduler,
                sigreg,
                config,
                epoch_number,
                global_step,
                best_val_loss,
                wandb_run_id,
                base_weights_sha256,
            )
            torch.save(checkpoint_state, run_dir / "last.pt")
            save_every = checkpoint_config.get("save_every_epochs", 0)
            if save_every > 0 and epoch_number % save_every == 0:
                torch.save(checkpoint_state, run_dir / f"epoch-{epoch_number:04d}.pt")

        if run is not None:
            artifact = wandb_module.Artifact(
                name=f"{_run_slug(config)}-{wandb_run_id}",
                type="model",
                metadata={
                    "base_weights_sha256": base_weights_sha256,
                    "best_val_loss": best_val_loss,
                },
            )
            artifact.add_file(str(run_dir / "best.pt"))
            artifact.add_file(str(run_dir / "train.yaml"))
            run.log_artifact(artifact)
    finally:
        if run is not None:
            run.finish()

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="train.yaml",
        help="Path to YAML training configuration (default: train.yaml)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    output_dir = train(args.config)
    LOGGER.info("Training outputs saved to %s", output_dir)


if __name__ == "__main__":
    main()
