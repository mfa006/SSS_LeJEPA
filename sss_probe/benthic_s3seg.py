"""BenthicDINO S3Seg linear probing on pre-split sonar datasets."""

import importlib
import json
import os
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .config import ACOUSTIC_CLASSES
from .dataset import SSSDataset
from .metrics import compute_pca_feature_map, compute_segmentation_metrics_from_confusion


_STAGE_NAMES = ("stage0", "stage1", "stage2", "stage3", "stage4_fused")
_SCRATCH_RESERVE_BYTES = 1024**3


def _benthic_utils():
    benthic_root = "/home/rahul/BenthicDINO"
    if benthic_root not in sys.path:
        sys.path.insert(0, benthic_root)
    return importlib.import_module("src.utils")


def _downsample_masks(
    masks: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    source_height, source_width = masks.shape[1:]
    row_indices = ((np.arange(height) + 0.5) * (source_height / height)).astype(int)
    col_indices = ((np.arange(width) + 0.5) * (source_width / width)).astype(int)
    return masks[:, row_indices[:, None], col_indices]


def _resolve_stage_index(feature_variant: str) -> int:
    if feature_variant == "fused":
        return _STAGE_NAMES.index("stage4_fused")
    if feature_variant in _STAGE_NAMES:
        return _STAGE_NAMES.index(feature_variant)
    raise ValueError(
        f"Unsupported BenthicDINO feature variant {feature_variant!r}; "
        f"choose 'fused' or one of {_STAGE_NAMES}."
    )


def _make_loader(
    dataset: SSSDataset,
    batch_size: int,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    loader_options = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_options["prefetch_factor"] = 2
        if device.type == "cuda":
            loader_options["multiprocessing_context"] = "spawn"
    return DataLoader(dataset, **loader_options)


def _extract_full_features_to_memmap(
    model: torch.nn.Module,
    dataset: SSSDataset,
    inference_fn,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    stage_indices: Sequence[int],
    scratch_dir: str,
    work_dir: str,
) -> Tuple[Dict[int, np.memmap], Dict[int, np.ndarray]]:
    if len(dataset) == 0:
        raise ValueError("Cannot fit the BenthicDINO probe on an empty train split.")
    if not stage_indices or any(
        index < 0 or index >= len(_STAGE_NAMES) for index in stage_indices
    ):
        raise ValueError(f"Invalid BenthicDINO feature-stage indices: {stage_indices}.")

    os.makedirs(scratch_dir, exist_ok=True)
    loader = _make_loader(dataset, batch_size, device, num_workers)
    feature_stores: Dict[int, np.memmap] = {}
    label_stores: Dict[int, np.ndarray] = {}
    stage_shapes: Dict[int, Tuple[int, int, int]] = {}

    for batch_start, batch in enumerate(
        tqdm(loader, desc="Extracting all train-grid features", unit="batch")
    ):
        _, _, stage_outputs = inference_fn(
            model,
            batch["image"],
            device=device,
            normalize=False,
            return_tensors=True,
            include_embeddings=False,
            feature_indices=stage_indices,
        )
        if len(stage_outputs) != len(stage_indices):
            raise RuntimeError(
                f"BenthicDINO returned {len(stage_outputs)} feature stages; "
                f"expected {len(stage_indices)}."
            )

        masks = batch["mask"].numpy()
        batch_count = len(batch["image"])
        start = batch_start * batch_size
        end = start + batch_count

        for stage_index, stage_batch in zip(stage_indices, stage_outputs):
            if stage_batch.ndim != 4 or stage_batch.shape[0] != batch_count:
                raise RuntimeError(
                    f"Unexpected {_STAGE_NAMES[stage_index]} output shape: "
                    f"{tuple(stage_batch.shape)}"
                )
            _, channels, height, width = stage_batch.shape
            stage_shape = (height, width, channels)
            if stage_index not in feature_stores:
                pixels_per_tile = height * width
                required_bytes = (
                    len(dataset)
                    * pixels_per_tile
                    * channels
                    * np.dtype(np.float32).itemsize
                )
                free_bytes = shutil.disk_usage(scratch_dir).free
                required_with_reserve = required_bytes + _SCRATCH_RESERVE_BYTES
                if free_bytes < required_with_reserve:
                    raise OSError(
                        "Exact BenthicDINO fitting needs a disk-backed float32 "
                        f"feature matrix of {required_bytes / 1024**3:.1f} GiB "
                        f"plus {_SCRATCH_RESERVE_BYTES / 1024**3:.0f} GiB free "
                        f"space at {scratch_dir!r}; only "
                        f"{free_bytes / 1024**3:.1f} GiB is available. "
                        "Free space or set benthic_dino.scratch_dir to a "
                        "filesystem with sufficient capacity."
                    )
                feature_stores[stage_index] = np.memmap(
                    os.path.join(work_dir, f"{_STAGE_NAMES[stage_index]}.float32"),
                    mode="w+",
                    dtype=np.float32,
                    shape=(len(dataset), pixels_per_tile, channels),
                )
                label_stores[stage_index] = np.empty(
                    (len(dataset), pixels_per_tile), dtype=np.uint8
                )
                stage_shapes[stage_index] = stage_shape
            elif stage_shapes[stage_index] != stage_shape:
                raise RuntimeError(
                    f"Inconsistent {_STAGE_NAMES[stage_index]} dimensions across batches."
                )

            downsampled_masks = _downsample_masks(masks, height, width)
            flat_features = (
                stage_batch.flatten(2)
                .transpose(1, 2)
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
            )
            feature_stores[stage_index][start:end] = flat_features
            label_stores[stage_index][start:end] = downsampled_masks.reshape(
                batch_count, height * width
            )

    if set(feature_stores) != set(stage_indices):
        raise RuntimeError("Did not extract all requested BenthicDINO feature stages.")
    for feature_store in feature_stores.values():
        feature_store.flush()
    return feature_stores, label_stores


def _make_original_linear_probe(seed: int) -> Pipeline:
    return Pipeline(
        [
            ("standard_scaler", StandardScaler(copy=False)),
            (
                "sgd_classifier",
                SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=1e-4,
                    max_iter=1000,
                    tol=1e-3,
                    early_stopping=True,
                    validation_fraction=0.1,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def _fit_linear_probes(
    feature_stores: Dict[int, np.ndarray],
    label_stores: Dict[int, np.ndarray],
    n_train_tiles: int,
    few_shot: Sequence[float],
    seed: int,
) -> Tuple[Dict[Tuple[int, float], Pipeline], Dict[Tuple[int, float], Dict[str, Any]]]:
    probes: Dict[Tuple[int, float], Pipeline] = {}
    fit_summaries: Dict[Tuple[int, float], Dict[str, Any]] = {}

    for stage_index, stage_features in feature_stores.items():
        if stage_index not in label_stores:
            raise ValueError(f"Missing labels for {_STAGE_NAMES[stage_index]}.")
        stage_labels = label_stores[stage_index]
        if len(stage_features) != n_train_tiles or len(stage_labels) != n_train_tiles:
            raise ValueError("Feature and label tile counts do not match the train split.")
        channels = stage_features.shape[-1]

        for shot in few_shot:
            if not 0 < shot <= 1:
                raise ValueError(f"Few-shot fraction must be in (0, 1], got {shot}.")
            tile_count = int(shot * n_train_tiles)
            if tile_count < 1:
                raise ValueError(
                    f"Few-shot fraction {shot:.0%} selects no train tiles."
                )

            x_train = stage_features[:tile_count].reshape(-1, channels)
            y_train = stage_labels[:tile_count].reshape(-1)
            if np.unique(y_train).size < 2:
                raise ValueError(
                    f"{_STAGE_NAMES[stage_index]} at {shot:.0%} shot contains "
                    "fewer than two classes."
                )

            probe = _make_original_linear_probe(seed)
            probe.fit(x_train, y_train)
            sgd_classifier = probe.named_steps["sgd_classifier"]
            probes[(stage_index, float(shot))] = probe
            fit_summaries[(stage_index, float(shot))] = {
                "training_tiles": tile_count,
                "training_locations": int(len(y_train)),
                "feature_channels": int(channels),
                "n_iter": int(sgd_classifier.n_iter_),
                "t": float(sgd_classifier.t_),
                "classes": [int(class_id) for class_id in sgd_classifier.classes_],
                "estimator": "StandardScaler + SGDClassifier",
                "sgd_parameters": {
                    "loss": sgd_classifier.loss,
                    "penalty": sgd_classifier.penalty,
                    "alpha": sgd_classifier.alpha,
                    "max_iter": sgd_classifier.max_iter,
                    "tol": sgd_classifier.tol,
                    "early_stopping": sgd_classifier.early_stopping,
                    "validation_fraction": sgd_classifier.validation_fraction,
                    "class_weight": sgd_classifier.class_weight,
                    "random_state": sgd_classifier.random_state,
                    "n_jobs": sgd_classifier.n_jobs,
                },
            }
            print(
                f"Fitted {_STAGE_NAMES[stage_index]} sklearn linear probe using "
                f"{len(y_train):,} feature-grid locations "
                f"({sgd_classifier.n_iter_} iterations)."
            )

    return probes, fit_summaries


def _compute_s3seg_metrics(
    predictions: np.ndarray,
    truth: np.ndarray,
    num_classes: int,
) -> Dict[str, Any]:
    pred = predictions.reshape(-1).astype(np.int64, copy=False)
    true = truth.reshape(-1).astype(np.int64, copy=False)
    valid = (
        (true >= 0)
        & (true < num_classes)
        & (pred >= 0)
        & (pred < num_classes)
    )
    confusion = np.bincount(
        true[valid] * num_classes + pred[valid],
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)

    true_support = confusion.sum(axis=1)
    predicted_support = confusion.sum(axis=0)
    true_positive = np.diag(confusion)
    unions = true_support + predicted_support - true_positive
    dice_denominators = true_support + predicted_support
    precisions = np.divide(
        true_positive,
        predicted_support,
        out=np.zeros(num_classes, dtype=np.float64),
        where=predicted_support != 0,
    )
    recalls = np.divide(
        true_positive,
        true_support,
        out=np.zeros(num_classes, dtype=np.float64),
        where=true_support != 0,
    )
    f1_scores = np.divide(
        2 * precisions * recalls,
        precisions + recalls,
        out=np.zeros(num_classes, dtype=np.float64),
        where=(precisions + recalls) != 0,
    )
    ious = np.divide(
        true_positive,
        unions,
        out=np.zeros(num_classes, dtype=np.float64),
        where=unions != 0,
    )
    dices = np.divide(
        2 * true_positive,
        dice_denominators,
        out=np.zeros(num_classes, dtype=np.float64),
        where=dice_denominators != 0,
    )
    total = int(true_support.sum())
    metrics: Dict[str, Any] = {
        "pixel_accuracy": float(true_positive.sum() / total) if total else 0.0,
        "mIoU": float(ious.mean()),
        "mDice": float(dices.mean()),
        "macro_precision": float(precisions.mean()),
        "macro_recall": float(recalls.mean()),
        "macro_f1": float(f1_scores.mean()),
    }
    for class_id in range(num_classes):
        metrics[f"iou_class_{class_id}"] = float(ious[class_id])
        metrics[f"dice_class_{class_id}"] = float(dices[class_id])
        metrics[f"precision_class_{class_id}"] = float(precisions[class_id])
        metrics[f"recall_class_{class_id}"] = float(recalls[class_id])
        metrics[f"f1_class_{class_id}"] = float(f1_scores[class_id])
        metrics[f"support_class_{class_id}"] = int(true_support[class_id])
    return metrics


def _upsample_decision_scores(
    decision_scores: np.ndarray,
    classes: np.ndarray,
    grid_shape: Tuple[int, int],
    output_shape: Tuple[int, int],
) -> np.ndarray:
    scores = np.asarray(decision_scores)
    class_ids = np.asarray(classes)
    if scores.ndim == 1:
        if len(class_ids) != 2:
            raise ValueError("One-dimensional decision scores require a binary classifier.")
        scores = np.column_stack((-scores, scores))
    if scores.ndim != 2 or scores.shape[1] != len(class_ids):
        raise ValueError(
            f"Expected decision scores shaped [locations, {len(class_ids)}], "
            f"received {scores.shape}."
        )
    height, width = grid_shape
    if scores.shape[0] != height * width:
        raise ValueError(
            f"Expected {height * width} grid scores, received {scores.shape[0]}."
        )

    score_map = torch.from_numpy(
        np.ascontiguousarray(
            scores.T.reshape(1, len(class_ids), height, width),
            dtype=np.float32,
        )
    )
    upsampled_scores = F.interpolate(
        score_map,
        size=output_shape,
        mode="bilinear",
        align_corners=False,
    )
    predicted_indices = upsampled_scores.argmax(dim=1)[0].numpy()
    return class_ids[predicted_indices].astype(np.uint8, copy=False)


class PixelLinearProbe(nn.Module):
    """Per-location linear classifier used by the GPU BenthicDINO probe.

    Logits are produced on the fused feature grid, then bilinearly resized to
    the sonar tile before the class decision. Argmax on the coarse grid is what
    made the saved masks look pixelated.
    """

    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(feature_dim))
        self.register_buffer("feature_scale", torch.ones(feature_dim))
        self.linear = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        normalized = (features - self.feature_mean) / self.feature_scale
        return self.linear(normalized)

    def forward_logits(
        self,
        features: torch.Tensor,
        out_size: Tuple[int, int],
    ) -> torch.Tensor:
        mean = self.feature_mean.view(1, -1, 1, 1)
        scale = self.feature_scale.view(1, -1, 1, 1)
        normalized = (features - mean) / scale
        weight = self.linear.weight.view(self.linear.out_features, -1, 1, 1)
        logits = F.conv2d(normalized, weight, self.linear.bias)
        return F.interpolate(
            logits,
            size=out_size,
            mode="bilinear",
            align_corners=False,
        )


def _extract_tile_samples(
    model: torch.nn.Module,
    dataset: SSSDataset,
    inference_fn,
    device: torch.device,
    batch_size: int,
    pixels_per_tile: int,
    seed: int,
    num_workers: int = 0,
    stage_indices: Sequence[int] = (4,),
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    loader = _make_loader(dataset, batch_size, device, num_workers)
    feature_samples: Dict[int, np.ndarray] = {}
    label_samples: Dict[int, np.ndarray] = {}
    rng = np.random.default_rng(seed)

    for batch_start, batch in enumerate(
        tqdm(loader, desc="Sampling pixels from current tiles", unit="batch")
    ):
        _, _, stage_outputs = inference_fn(
            model,
            batch["image"],
            device=device,
            normalize=False,
            return_tensors=True,
            include_embeddings=False,
            feature_indices=stage_indices,
        )
        masks = batch["mask"].numpy()
        start = batch_start * batch_size
        batch_count = len(batch["image"])
        for stage_index, stage_batch in zip(stage_indices, stage_outputs):
            _, channels, height, width = stage_batch.shape
            sample_count = min(pixels_per_tile, height * width)
            if stage_index not in feature_samples:
                feature_samples[stage_index] = np.empty(
                    (len(dataset), sample_count, channels), dtype=np.float16
                )
                label_samples[stage_index] = np.empty(
                    (len(dataset), sample_count), dtype=np.uint8
                )
            downsampled_masks = _downsample_masks(masks, height, width)
            pixel_indices = np.empty((batch_count, sample_count), dtype=np.int64)
            for item_index in range(batch_count):
                pixel_indices[item_index] = rng.choice(
                    height * width, size=sample_count, replace=False
                )
                label_samples[stage_index][start + item_index] = (
                    downsampled_masks[item_index].reshape(-1)[pixel_indices[item_index]]
                )
            indices = torch.as_tensor(pixel_indices, device=stage_batch.device)
            batch_indices = torch.arange(batch_count, device=stage_batch.device)[:, None]
            flat_features = stage_batch.flatten(2).transpose(1, 2)
            sampled = flat_features[batch_indices, indices]
            feature_samples[stage_index][start : start + batch_count] = (
                sampled.detach().to(device="cpu", dtype=torch.float16).numpy()
            )
    return feature_samples, label_samples


def _feature_normalization(
    features: np.ndarray,
    device: torch.device,
    tile_chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, pixels_per_tile, feature_dim = features.shape
    count = 0
    mean = torch.zeros(feature_dim, dtype=torch.float32, device=device)
    sum_squared_deviations = torch.zeros_like(mean)
    with torch.no_grad():
        for start in range(0, len(features), tile_chunk_size):
            tile_chunk = features[start : start + tile_chunk_size]
            chunk = torch.from_numpy(tile_chunk.reshape(-1, feature_dim)).to(
                device=device, dtype=torch.float32, non_blocking=device.type == "cuda"
            )
            chunk_count = len(tile_chunk) * pixels_per_tile
            chunk_mean = chunk.mean(dim=0)
            chunk_variance = chunk.var(dim=0, unbiased=False)
            combined_count = count + chunk_count
            delta = chunk_mean - mean
            sum_squared_deviations += (
                chunk_variance * chunk_count
                + delta.square() * (count * chunk_count / max(combined_count, 1))
            )
            mean += delta * (chunk_count / combined_count)
            count = combined_count
    scale = torch.sqrt(sum_squared_deviations / count).clamp_min(1e-6)
    return mean, scale


def _make_feature_loader(
    features: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    device: torch.device,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    feature_dim = features.shape[-1]
    feature_tensor = torch.from_numpy(np.ascontiguousarray(features.reshape(-1, feature_dim)))
    label_tensor = torch.from_numpy(np.ascontiguousarray(labels.reshape(-1), dtype=np.int64))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        TensorDataset(feature_tensor, label_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator,
    )


@torch.no_grad()
def _evaluate_sampled_probe(
    probe: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> Dict[str, float]:
    probe.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    total_loss = 0.0
    sample_count = 0
    for features, labels in loader:
        features = features.to(device, dtype=torch.float32, non_blocking=device.type == "cuda")
        labels = labels.to(device, non_blocking=device.type == "cuda")
        logits = probe(features)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        encoded = labels * num_classes + predictions
        confusion += torch.bincount(encoded, minlength=num_classes * num_classes).reshape(
            num_classes, num_classes
        )
        total_loss += loss.item() * len(labels)
        sample_count += len(labels)
    metrics = compute_segmentation_metrics_from_confusion(confusion.cpu().numpy())
    metrics["loss"] = total_loss / sample_count
    return metrics


def train_fresh_benthic_probe(
    model: torch.nn.Module,
    train_dataset: SSSDataset,
    val_dataset: SSSDataset,
    inference_fn,
    device: torch.device,
    stage_index: int,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    pixels_per_tile: int = 256,
    classifier_batch_size: int = 8192,
    seed: int = 42,
) -> PixelLinearProbe:
    """Fit a new GPU linear probe from the current tiles.

    Samples are computed in this run. No feature-cache file and no previous
    probe checkpoint are read.
    """
    train_features, train_labels = _extract_tile_samples(
        model,
        train_dataset,
        inference_fn,
        device,
        batch_size,
        pixels_per_tile,
        seed,
        stage_indices=(stage_index,),
    )
    val_features, val_labels = _extract_tile_samples(
        model,
        val_dataset,
        inference_fn,
        device,
        batch_size,
        pixels_per_tile,
        seed + 1,
        stage_indices=(stage_index,),
    )
    x_train = train_features[stage_index]
    y_train = train_labels[stage_index]
    channels = x_train.shape[-1]
    mean, scale = _feature_normalization(x_train, device)
    probe = PixelLinearProbe(channels, len(ACOUSTIC_CLASSES)).to(device)
    with torch.no_grad():
        probe.feature_mean.copy_(mean)
        probe.feature_scale.copy_(scale)

    counts = np.bincount(y_train.reshape(-1), minlength=len(ACOUSTIC_CLASSES))
    present = counts > 0
    class_weights = np.zeros(len(ACOUSTIC_CLASSES), dtype=np.float32)
    class_weights[present] = counts.sum() / (present.sum() * counts[present])
    criterion = nn.CrossEntropyLoss(
        weight=torch.as_tensor(class_weights, device=device)
    )
    optimizer = optim.AdamW(probe.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    train_loader = _make_feature_loader(
        x_train, y_train, classifier_batch_size, device, shuffle=True, seed=seed
    )
    val_loader = _make_feature_loader(
        val_features[stage_index],
        val_labels[stage_index],
        classifier_batch_size,
        device,
        shuffle=False,
        seed=seed,
    )

    best_state = None
    best_miou = -1.0
    for epoch in range(1, epochs + 1):
        probe.train()
        total_loss = 0.0
        seen = 0
        for features, labels in train_loader:
            features = features.to(device, dtype=torch.float32, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(probe(features), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
        scheduler.step()
        metrics = _evaluate_sampled_probe(
            probe, val_loader, criterion, device, len(ACOUSTIC_CLASSES)
        )
        print(
            f"Epoch {epoch}/{epochs}: train loss={total_loss / seen:.4f}, "
            f"sampled val mIoU={metrics['mIoU']:.4f}"
        )
        if metrics["mIoU"] > best_miou:
            best_miou = metrics["mIoU"]
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in probe.state_dict().items()
            }
    if best_state is not None:
        probe.load_state_dict(best_state)
    probe.eval()
    return probe


def load_pixel_linear_probe(checkpoint_path: str, device: torch.device) -> PixelLinearProbe:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    feature_dim = int(state["linear.weight"].shape[1])
    num_classes = int(state["linear.weight"].shape[0])
    probe = PixelLinearProbe(feature_dim, num_classes)
    probe.load_state_dict(state)
    probe.to(device).eval()
    return probe


def save_bilinear_probe_predictions(
    model: torch.nn.Module,
    dataset: SSSDataset,
    probe: PixelLinearProbe,
    inference_fn,
    device: torch.device,
    stage_index: int,
    output_path: str,
    n_samples: int = 3,
) -> None:
    """Draw test tiles with class scores resized to the mask before argmax."""
    if len(dataset) == 0:
        raise ValueError("Cannot create test prediction plots from an empty dataset.")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sample_count = min(n_samples, len(dataset))
    fig, axes = plt.subplots(sample_count, 4, figsize=(16, 3.8 * sample_count))
    if sample_count == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_index in range(sample_count):
        tile_index = row_index * 5 % len(dataset)
        sample = dataset[tile_index]
        image = sample["image"].unsqueeze(0).to(device)
        ground_truth = sample["mask"].numpy()

        with torch.no_grad():
            _, _, stage_outputs = inference_fn(
                model,
                image,
                device=device,
                normalize=False,
                return_tensors=True,
                include_embeddings=False,
                feature_indices=(stage_index,),
            )
            stage_features = stage_outputs[0]
            if stage_features.ndim == 3:
                stage_features = stage_features.unsqueeze(0)
            logits = probe.forward_logits(
                stage_features,
                out_size=(ground_truth.shape[0], ground_truth.shape[1]),
            )
            prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8, copy=False)
            pca_map = compute_pca_feature_map(
                stage_features.cpu(), out_size=ground_truth.shape
            )

        config = getattr(dataset, "config", None)
        mean = float(getattr(config, "benthic_mean", 0.0))
        std = float(getattr(config, "benthic_std", 1.0))
        gray_tile = (sample["image"][0].numpy() * std + mean).clip(0, 1)
        filename = sample.get("filename", f"tile {tile_index}")
        panels = (
            (gray_tile, "copper", f"Test Tile\n{filename}"),
            (ground_truth, "tab10", "Ground Truth Mask"),
            (pca_map, None, "BenthicDINO PCA Features"),
            (prediction, "tab10", "Linear Probe Prediction"),
        )
        for axis, (image_data, color_map, title) in zip(axes[row_index], panels):
            axis.imshow(
                image_data,
                cmap=color_map,
                vmin=0 if color_map == "tab10" else None,
                vmax=len(ACOUSTIC_CLASSES) - 1 if color_map == "tab10" else None,
                interpolation="nearest",
            )
            axis.set_title(title, fontsize=9)
            axis.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved BenthicDINO test predictions to: {output_path}")


def _evaluate_split(
    model: torch.nn.Module,
    dataset: SSSDataset,
    split_name: str,
    classifiers: Dict[Tuple[int, float], Pipeline],
    inference_fn,
    report_fn,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    stage_indices: Sequence[int],
) -> List[Dict[str, Any]]:
    loader = _make_loader(dataset, batch_size, device, num_workers)
    stage_truth: Dict[int, np.ndarray] = {}
    predictions: Dict[Tuple[int, float], np.ndarray] = {}
    stage_shapes: Dict[int, Tuple[int, int]] = {}

    for batch_start, batch in enumerate(
        tqdm(loader, desc=f"Evaluating {split_name} on {device}", unit="batch")
    ):
        _, _, stage_outputs = inference_fn(
            model,
            batch["image"],
            device=device,
            normalize=False,
            return_tensors=True,
            include_embeddings=False,
            feature_indices=stage_indices,
        )
        masks = batch["mask"].numpy()
        start = batch_start * batch_size
        end = start + len(batch["image"])

        for stage_index, stage_batch in zip(stage_indices, stage_outputs):
            _, channels, height, width = stage_batch.shape
            mask_grid = _downsample_masks(masks, height, width)
            if stage_index not in stage_truth:
                stage_truth[stage_index] = np.empty(
                    (len(dataset), height, width), dtype=np.uint8
                )
                stage_shapes[stage_index] = (height, width)
                for classifier_stage, shot in classifiers:
                    if classifier_stage == stage_index:
                        predictions[(stage_index, shot)] = np.empty(
                            (len(dataset), height, width), dtype=np.uint8
                        )
            elif stage_shapes[stage_index] != (height, width):
                raise RuntimeError(
                    f"Inconsistent {_STAGE_NAMES[stage_index]} grid across batches."
                )

            stage_truth[stage_index][start:end] = mask_grid
            x_eval = (
                stage_batch.flatten(2)
                .transpose(1, 2)
                .reshape(-1, channels)
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
            )
            for (classifier_stage, shot), classifier in classifiers.items():
                if classifier_stage != stage_index:
                    continue
                predicted = classifier.predict(x_eval)
                predictions[(stage_index, shot)][start:end] = predicted.reshape(
                    len(batch["image"]), height, width
                ).astype(np.uint8, copy=False)

    records: List[Dict[str, Any]] = []
    labels = sorted(ACOUSTIC_CLASSES)
    for (stage_index, shot), predicted in predictions.items():
        truth = stage_truth[stage_index]
        report, _ = report_fn(
            truth.reshape(-1), predicted.reshape(-1), labels=labels
        )
        metric_values = _compute_s3seg_metrics(
            predicted, truth, num_classes=len(labels)
        )
        record = {
            "split": split_name,
            "stage": _STAGE_NAMES[stage_index],
            "method": "sklearn_sgd_log_loss",
            "metric_unit": "feature_grid_cell",
            "few_shot": shot,
            "grid_height": int(predicted.shape[1]),
            "grid_width": int(predicted.shape[2]),
            **metric_values,
            "class_iou": {
                str(label): metric_values[f"iou_class_{label}"] for label in labels
            },
            "class_support": {
                str(label): metric_values[f"support_class_{label}"] for label in labels
            },
            "report": report,
        }
        records.append(record)
        print(
            f"{split_name} {record['stage']} sklearn_sgd_log_loss {shot:.0%}: "
            f"grid-cell accuracy={record['pixel_accuracy']:.4f}, "
            f"mIoU={record['mIoU']:.4f}"
        )
    return records


def _save_test_prediction_plot(
    model: torch.nn.Module,
    dataset: SSSDataset,
    classifier: Pipeline,
    inference_fn,
    device: torch.device,
    stage_index: int,
    output_path: str,
    n_samples: int = 3,
) -> None:
    if len(dataset) == 0:
        raise ValueError("Cannot create test prediction plots from an empty dataset.")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sample_count = min(n_samples, len(dataset))
    fig, axes = plt.subplots(sample_count, 4, figsize=(16, 3.8 * sample_count))
    if sample_count == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_index in range(sample_count):
        tile_index = row_index * 5 % len(dataset)
        sample = dataset[tile_index]
        image = sample["image"].unsqueeze(0).to(device)
        ground_truth = sample["mask"].numpy()

        with torch.no_grad():
            _, _, stage_outputs = inference_fn(
                model,
                image,
                device=device,
                normalize=False,
                return_tensors=True,
                include_embeddings=False,
                feature_indices=(stage_index,),
            )
            stage_features = stage_outputs[0]
            _, channels, height, width = stage_features.shape
            x_eval = (
                stage_features.flatten(2)
                .transpose(1, 2)
                .reshape(-1, channels)
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
            )
            prediction = _upsample_decision_scores(
                classifier.decision_function(x_eval),
                classifier.classes_,
                (height, width),
                ground_truth.shape,
            )
            pca_map = compute_pca_feature_map(
                stage_features.cpu(), out_size=ground_truth.shape
            )

        config = getattr(dataset, "config", None)
        mean = float(getattr(config, "benthic_mean", 0.0))
        std = float(getattr(config, "benthic_std", 1.0))
        gray_tile = (sample["image"][0].numpy() * std + mean).clip(0, 1)
        filename = sample.get("filename", f"tile {tile_index}")
        panels = (
            (gray_tile, "copper", f"Test Tile\n{filename}"),
            (ground_truth, "tab10", "Ground Truth Mask"),
            (pca_map, None, "BenthicDINO PCA Features"),
            (prediction, "tab10", "Linear Probe Prediction\n(bilinear score resize)"),
        )
        for axis, (image_data, color_map, title) in zip(axes[row_index], panels):
            axis.imshow(
                image_data,
                cmap=color_map,
                vmin=0 if color_map == "tab10" else None,
                vmax=len(ACOUSTIC_CLASSES) - 1 if color_map == "tab10" else None,
            )
            axis.set_title(title, fontsize=9)
            axis.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved BenthicDINO test predictions to: {output_path}")


def run_benthic_s3seg_benchmark(
    model: torch.nn.Module,
    train_dataset: SSSDataset,
    val_dataset: SSSDataset,
    test_dataset: SSSDataset,
    device: str,
    results_dir: str,
    checkpoint_dir: str = "eval/checkpoints",
    config_file: str = "",
    batch_size: int = 8,
    few_shot: Sequence[float] = (1.0,),
    feature_variant: str = "fused",
    scratch_dir: str = "/tmp",
    num_workers: int = 0,
) -> Dict[str, Any]:
    if batch_size < 1:
        raise ValueError(f"Feature batch size must be positive, got {batch_size}.")
    if len(few_shot) != 1:
        raise ValueError(
            "The BenthicDINO artifact pipeline currently supports exactly one "
            "few-shot fraction."
        )
    if num_workers < 0:
        raise ValueError(f"DataLoader worker count cannot be negative, got {num_workers}.")

    stage_index = _resolve_stage_index(feature_variant)
    stage_indices = (stage_index,)
    utils = _benthic_utils()
    torch_device = torch.device(device)
    model.eval()
    os.makedirs(scratch_dir, exist_ok=True)

    print(
        f"Training pool: {len(train_dataset)} tiles; "
        f"{few_shot[0]:.0%} shot uses the corresponding prefix of this split."
    )
    with tempfile.TemporaryDirectory(
        prefix="benthic_s3seg_", dir=scratch_dir
    ) as work_dir:
        train_features, train_labels = _extract_full_features_to_memmap(
            model=model,
            dataset=train_dataset,
            inference_fn=utils.run_inference,
            device=torch_device,
            batch_size=batch_size,
            num_workers=num_workers,
            stage_indices=stage_indices,
            scratch_dir=scratch_dir,
            work_dir=work_dir,
        )
        classifiers, fit_summaries = _fit_linear_probes(
            train_features,
            train_labels,
            len(train_dataset),
            few_shot,
            seed=42,
        )
        del train_features, train_labels

    records = _evaluate_split(
        model,
        val_dataset,
        "val",
        classifiers,
        utils.run_inference,
        utils.generate_evaluation_report,
        torch_device,
        batch_size,
        num_workers,
        stage_indices,
    )
    records.extend(
        _evaluate_split(
            model,
            test_dataset,
            "test",
            classifiers,
            utils.run_inference,
            utils.generate_evaluation_report,
            torch_device,
            batch_size,
            num_workers,
            stage_indices,
        )
    )

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)
    classifier_key = (stage_index, float(few_shot[0]))
    classifier = classifiers[classifier_key]
    fit_summary = fit_summaries[classifier_key]
    checkpoint_path = os.path.join(
        checkpoint_dir, "benthic_dino_linear_probe.joblib"
    )
    joblib.dump(classifier, checkpoint_path)

    val_metrics = next(record for record in records if record["split"] == "val")
    test_metrics = next(record for record in records if record["split"] == "test")
    prediction_plot_path = os.path.join(
        results_dir, "benthic_dino_test_predictions.png"
    )
    _save_test_prediction_plot(
        model,
        test_dataset,
        classifier,
        utils.run_inference,
        torch_device,
        stage_index,
        prediction_plot_path,
    )

    metrics_path = os.path.join(results_dir, "benthic_dino_metrics.json")
    artifacts = {
        "checkpoint": checkpoint_path,
        "test_predictions": prediction_plot_path,
    }
    with open(metrics_path, "w") as metrics_file:
        json.dump(
            {
                "model_name": "benthic_dino",
                "class_names": {
                    str(index): name for index, name in ACOUSTIC_CLASSES.items()
                },
                "config_file": config_file,
                "classifier_fit": fit_summary,
                "test_metrics": test_metrics,
                "val_metrics": val_metrics,
                "artifacts": artifacts,
            },
            metrics_file,
            indent=2,
        )
    print(f"Saved full BenthicDINO metrics to: {metrics_path}")

    output_path = os.path.join(results_dir, "benthic_dino_linear_probe.json")
    with open(output_path, "w") as result_file:
        json.dump(
            {
                "benchmark": "BenthicDINO S3Seg sklearn linear probe",
                "data_protocol": "pre-split train/val/test",
                "train_tile_count": len(train_dataset),
                "val_tile_count": len(val_dataset),
                "test_tile_count": len(test_dataset),
                "few_shot_tile_counts": [
                    {
                        "fraction": float(shot),
                        "tiles": int(shot * len(train_dataset)),
                    }
                    for shot in few_shot
                ],
                "feature_variant": feature_variant,
                "feature_extraction_device": str(torch_device),
                "classifier_device": "cpu",
                "classifier_fit": fit_summary,
                "artifacts": {
                    "metrics": metrics_path,
                    **artifacts,
                },
                "results": records,
            },
            result_file,
            indent=2,
        )
    print(f"Saved BenthicDINO S3Seg benchmark to: {output_path}")
    return {
        "results": records,
        "output_path": output_path,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "history": fit_summary,
    }
