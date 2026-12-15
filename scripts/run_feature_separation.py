#!/usr/bin/env python3
"""Visualize all four ConvNeXt-Tiny feature stages on one SSS image.

Compares:
  1. ImageNet-pretrained ConvNeXt-Tiny
  2. SSS-pretrained ConvNeXt-Tiny loaded from an encoder checkpoint

For each encoder, captures Stage 1-3 with forward hooks and obtains Stage 4
from model.forward_features() (therefore including the model's final norm).
PCA is fitted independently to the spatial feature vectors of this one image
at each stage. The resulting 3 PCs are rendered as an RGB feature map.

This is an exploratory visualization script, not a quantitative comparison
of PCA RGB colors across encoders, stages, or images. The output figure contains only the two row labels: ImageNet pretrained and SSS pretrained.
"""

import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA

# Ensure repository root is on sys.path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sss_probe.config import SSSDataConfig, SUPPORTED_BACKBONES
from sss_probe.dataset import (
    preprocess_sonar_array,
    preprocess_sonar_image,
)
from sss_probe.backbones import BackboneExtractor


# Standard ConvNeXt-Tiny stage channel dimensions.
CONVNEXT_TINY_STAGE_CHANNELS = (96, 192, 384, 768)
STAGE_NAMES = ("Stage 1", "Stage 2", "Stage 3", "Stage 4")


def read_sss_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    """Load and validate the metadata and encoder state from an SSS checkpoint."""
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SSS encoder checkpoint not found: {path}")

    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    checkpoint = torch.load(path, **load_kwargs)

    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Invalid checkpoint object: {path}")

    state_dict = checkpoint.get("encoder_state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError(
            "Checkpoint must contain an 'encoder_state_dict' mapping. "
            f"Checkpoint: {path}"
        )

    run_config = checkpoint.get("config")
    model_config = checkpoint.get("model")
    if not isinstance(model_config, Mapping) and isinstance(run_config, Mapping):
        model_config = run_config.get("model")

    if not isinstance(model_config, Mapping) or not model_config.get("name"):
        raise ValueError("Checkpoint is missing model.name metadata")

    model_name = str(model_config["name"])
    if model_name not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported model in checkpoint: {model_name}")
    if SUPPORTED_BACKBONES[model_name].family != "convnext":
        raise ValueError(
            f"This script expects a ConvNeXt checkpoint, got '{model_name}'"
        )

    preprocessing = checkpoint.get("preprocessing")
    if not isinstance(preprocessing, Mapping) and isinstance(run_config, Mapping):
        data_config = run_config.get("data")
        preprocessing = data_config if isinstance(data_config, Mapping) else None

    if not isinstance(preprocessing, Mapping):
        raise ValueError("Checkpoint is missing its preprocessing configuration")

    required = {
        "target_size",
        "input_channels",
        "preprocessing",
        "enable_contrast_stretch",
        "p_low",
        "p_high",
    }
    missing = required.difference(preprocessing)
    if missing:
        raise ValueError(
            "Checkpoint preprocessing metadata is missing: "
            + ", ".join(sorted(missing))
        )

    return {
        "path": str(path),
        "model_name": model_name,
        "encoder_state_dict": state_dict,
        "preprocessing": dict(preprocessing),
        "epoch": checkpoint.get("epoch"),
    }


def data_config_from_checkpoint(preprocessing: Mapping[str, Any]) -> SSSDataConfig:
    defaults = SSSDataConfig()
    return SSSDataConfig(
        target_size=tuple(preprocessing.get("target_size", defaults.target_size)),
        input_channels=preprocessing.get("input_channels", defaults.input_channels),
        preprocessing=preprocessing.get("preprocessing", defaults.preprocessing),
        enable_contrast_stretch=preprocessing.get(
            "enable_contrast_stretch", defaults.enable_contrast_stretch
        ),
        p_low=preprocessing.get("p_low", defaults.p_low),
        p_high=preprocessing.get("p_high", defaults.p_high),
    )


def preprocess_one_image(
    image_path: Path,
    data_config: SSSDataConfig,
    checkpoint_preprocessing: Mapping[str, Any],
) -> Tuple[Any, torch.Tensor]:
    """Use the SSS checkpoint's preprocessing for both encoders."""
    options = {
        "target_size": data_config.target_size,
        "enable_contrast_stretch": data_config.enable_contrast_stretch,
        "p_low": data_config.p_low,
        "p_high": data_config.p_high,
        "input_channels": data_config.input_channels,
        "preprocessing": data_config.preprocessing,
        "benthic_mean": data_config.benthic_mean,
        "benthic_std": data_config.benthic_std,
    }

    if image_path.suffix.lower() == ".npz":
        npz_key = str(checkpoint_preprocessing.get("npz_key", "data"))
        with np.load(image_path, allow_pickle=False) as archive:
            if npz_key not in archive.files:
                raise KeyError(
                    f"NPZ key '{npz_key}' not found in {image_path}; "
                    f"available keys: {archive.files}"
                )
            return preprocess_sonar_array(archive[npz_key], **options)

    return preprocess_sonar_image(str(image_path), **options)


def load_sss_weights(extractor: BackboneExtractor, checkpoint: Mapping[str, Any]) -> None:
    if extractor.model_name != checkpoint["model_name"]:
        raise ValueError(
            f"Extractor is '{extractor.model_name}', but checkpoint is "
            f"'{checkpoint['model_name']}'"
        )
    extractor.model.load_state_dict(checkpoint["encoder_state_dict"], strict=True)
    extractor.model.eval()
    for parameter in extractor.model.parameters():
        parameter.requires_grad_(False)
    print(f"Loaded SSS encoder: {checkpoint['path']}")


def as_nchw(feature: torch.Tensor, expected_channels: int, stage_name: str) -> torch.Tensor:
    """Convert a 4D feature tensor to NCHW using the known stage channel count."""
    if not isinstance(feature, torch.Tensor):
        raise TypeError(f"{stage_name} output is not a tensor: {type(feature)}")
    if feature.ndim != 4:
        raise RuntimeError(
            f"{stage_name} must be 4D, received shape {tuple(feature.shape)}"
        )

    if feature.shape[1] == expected_channels:
        return feature.contiguous()
    if feature.shape[-1] == expected_channels:
        return feature.permute(0, 3, 1, 2).contiguous()

    raise RuntimeError(
        f"Cannot identify channel axis for {stage_name}: shape={tuple(feature.shape)}, "
        f"expected channels={expected_channels}"
    )


def extract_all_convnext_stages(
    extractor: BackboneExtractor,
    image_batch: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Extract Stage 1-4 maps in NCHW format for one input image.

    Stage 1-3 are captured immediately after their corresponding stage modules.
    Stage 4 is taken from forward_features(), so it includes the model's final
    normalization, matching the final representation returned by the backbone.
    """
    model = extractor.model
    if not hasattr(model, "stages") or len(model.stages) != 4:
        raise RuntimeError(
            "Expected a timm ConvNeXt model exposing exactly four model.stages. "
            "Inspect your installed timm ConvNeXt implementation."
        )
    if image_batch.ndim != 4 or image_batch.shape[0] != 1:
        raise ValueError(
            f"Expected one image in [1,C,H,W] format, got {tuple(image_batch.shape)}"
        )

    captured: Dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(stage_index: int):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                if len(output) != 1 or not isinstance(output[0], torch.Tensor):
                    raise TypeError(
                        f"Unexpected output structure from ConvNeXt stage {stage_index + 1}"
                    )
                output = output[0]
            if not isinstance(output, torch.Tensor):
                raise TypeError(
                    f"ConvNeXt stage {stage_index + 1} did not return a tensor"
                )
            captured[stage_index] = output.detach()
        return hook

    # Capture the first three stage outputs. Stage 4 is captured through
    # forward_features() below, after the model's final normalization.
    for stage_index in range(3):
        handles.append(
            model.stages[stage_index].register_forward_hook(make_hook(stage_index))
        )

    try:
        with torch.inference_mode():
            final_features = model.forward_features(image_batch.to(extractor.device))
    finally:
        for handle in handles:
            handle.remove()

    if not isinstance(final_features, torch.Tensor):
        raise TypeError("model.forward_features() did not return a tensor")

    captured[3] = final_features.detach()

    stage_features: Dict[str, torch.Tensor] = {}
    for index, (stage_name, channels) in enumerate(
        zip(STAGE_NAMES, CONVNEXT_TINY_STAGE_CHANNELS)
    ):
        if index not in captured:
            raise RuntimeError(f"Did not capture {stage_name}")
        feature = as_nchw(captured[index], channels, stage_name).cpu()
        stage_features[stage_name] = feature

    return stage_features


def feature_map_to_pca_rgb(
    feature_map: torch.Tensor,
    output_size: Tuple[int, int],
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Fit per-image PCA over channels at each spatial position and return RGB.

    Input feature_map: [1,C,H,W] or [C,H,W].
    PCA samples: H*W spatial positions; PCA variables: C feature channels.
    """
    if feature_map.ndim == 4:
        if feature_map.shape[0] != 1:
            raise ValueError("PCA visualization expects a single-image feature map")
        feature_map = feature_map[0]
    if feature_map.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {tuple(feature_map.shape)}")

    channels, height, width = feature_map.shape
    if channels < 3 or height * width < 3:
        raise ValueError(
            f"Not enough features for 3-component PCA: shape={tuple(feature_map.shape)}"
        )

    # [C,H,W] -> [H,W,C] -> [H*W,C]
    samples = (
        feature_map.permute(1, 2, 0)
        .reshape(height * width, channels)
        .float()
        .cpu()
        .numpy()
    )
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)

    # PCA centers the data internally. Do not standardize each channel to unit
    # variance here: that can amplify low-variance/noisy channels.
    pca = PCA(n_components=3, whiten=False, svd_solver="full")
    projected = pca.fit_transform(samples)

    # Robustly scale each PC independently for display only.
    rgb_low_res = np.zeros((height, width, 3), dtype=np.float32)
    for component in range(3):
        plane = projected[:, component].reshape(height, width)
        low, high = np.percentile(plane, (1.0, 99.0))
        if not np.isfinite(low) or not np.isfinite(high) or high - low < 1e-8:
            rgb_low_res[:, :, component] = 0.5
        else:
            rgb_low_res[:, :, component] = np.clip(
                (plane - low) / (high - low), 0.0, 1.0
            )

    # Resize the 3-channel PCA grid, not the original high-dimensional features.
    rgb_tensor = torch.from_numpy(rgb_low_res).permute(2, 0, 1).unsqueeze(0)
    rgb_resized = F.interpolate(
        rgb_tensor,
        size=tuple(output_size),
        mode="bilinear",
        align_corners=False,
    )[0]
    rgb = rgb_resized.permute(1, 2, 0).clamp(0, 1).numpy()

    variance_explained = tuple(
        float(value * 100.0) for value in pca.explained_variance_ratio_
    )
    return (rgb * 255.0).round().astype(np.uint8), variance_explained


def display_image_array(image: Any) -> Tuple[np.ndarray, str]:
    """Convert the preprocessor's display image to an imshow array and cmap."""
    array = np.asarray(image)
    if array.ndim == 2:
        return array, "copper"
    if array.ndim == 3 and array.shape[2] == 1:
        return array[:, :, 0], "copper"
    if array.ndim == 3 and array.shape[2] in (3, 4):
        return array, None
    raise ValueError(f"Unsupported display image shape: {array.shape}")


def run_visualization(
    image_path: str,
    mask_path: str,
    checkpoint_path: str,
    output_path: str,
    device: str,
) -> None:
    checkpoint = read_sss_checkpoint(checkpoint_path)
    model_name = checkpoint["model_name"]
    preprocessing = checkpoint["preprocessing"]
    cfg = data_config_from_checkpoint(preprocessing)

    print("=" * 72)
    print("CONVNEXT-TINY SSS FEATURE PCA VISUALIZATION")
    print("=" * 72)
    print(f"Image:       {image_path}")
    print(f"Mask:        {mask_path}")
    print(f"Checkpoint:  {checkpoint['path']}")
    print(f"Model:       {model_name}")
    print(f"Device:      {device}")
    print(f"Input size:  {cfg.target_size}")

    # Use the SSS checkpoint's saved preprocessing for BOTH encoders.
    _, image_tensor = preprocess_one_image(
        Path(image_path), cfg, preprocessing
    )
    image_batch = image_tensor.unsqueeze(0).to(device)
    if image_batch.shape[1] != 3:
        raise ValueError(
            f"This ConvNeXt-Tiny configuration expects 3 input channels; "
            f"got {image_batch.shape[1]}"
        )

    # Construct the ImageNet baseline and SSS-pretrained model.
    imagenet_extractor = BackboneExtractor(
        model_name=model_name,
        device=device,
        pretrained=True,
    )
    imagenet_extractor.model.eval()

    sss_extractor = BackboneExtractor(
        model_name=model_name,
        device=device,
        pretrained=False,
    )
    load_sss_weights(sss_extractor, checkpoint)

    encoders = {
        "ImageNet pretrained": imagenet_extractor,
        "SSS pretrained": sss_extractor,
    }

    pca_maps: Dict[str, Dict[str, np.ndarray]] = {}
    pca_variance: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    feature_shapes: Dict[str, Dict[str, Tuple[int, int, int]]] = {}
    for encoder_name, extractor in encoders.items():
        print(f"\nExtracting {encoder_name} features...")
        stage_features = extract_all_convnext_stages(extractor, image_batch)
        pca_maps[encoder_name] = {}
        pca_variance[encoder_name] = {}
        feature_shapes[encoder_name] = {}

        for stage_name, feature in stage_features.items():
            rgb, variance = feature_map_to_pca_rgb(
                feature,
                output_size=tuple(cfg.target_size),
            )
            pca_maps[encoder_name][stage_name] = rgb
            pca_variance[encoder_name][stage_name] = variance
            # Store (channels, height, width) for the stage header.
            feature_shapes[encoder_name][stage_name] = tuple(feature.shape[1:])
            print(
                f"  {stage_name}: feature={tuple(feature.shape)}; "
                f"PC1={variance[0]:.2f}%, PC2={variance[1]:.2f}%, "
                f"PC3={variance[2]:.2f}%"
            )

    # Figure labels are deliberately limited to:
    # - row labels identifying the two pretrained encoders;
    # - stage headers identifying each feature level and its native shape;
    # - per-panel PCA explained-variance values;
    # - one concise PCA-method note clarifying independent fits and RGB order.
    # No checkpoint filenames or overall figure title are added.
    fig = plt.figure(figsize=(17.5, 8.0))
    grid = fig.add_gridspec(
        nrows=3,
        ncols=5,
        width_ratios=(1.55, 1.0, 1.0, 1.0, 1.0),
        height_ratios=(0.16, 1.0, 1.0),
        left=0.025,
        right=0.995,
        top=0.985,
        bottom=0.085,
        wspace=0.045,
        hspace=0.12,
    )

    # Stage names and native feature-map resolutions stay visible.
    header_ax = fig.add_subplot(grid[0, 0])
    header_ax.set_axis_off()
    for stage_index, stage_name in enumerate(STAGE_NAMES, start=1):
        header_ax = fig.add_subplot(grid[0, stage_index])
        header_ax.set_axis_off()
        # Both encoders have the same architecture and stage shapes.
        channels, height, width = feature_shapes["ImageNet pretrained"][stage_name]
        header_ax.text(
            0.5, 0.68, stage_name,
            ha="center", va="center", fontsize=12, fontweight="bold",
            transform=header_ax.transAxes,
        )
        header_ax.text(
            0.5, 0.20, f"{channels} channels · {height} × {width}",
            ha="center", va="center", fontsize=8.5,
            transform=header_ax.transAxes,
        )

    row_labels = ("ImageNet pretrained", "SSS pretrained")
    row_data = (
        pca_maps["ImageNet pretrained"],
        pca_maps["SSS pretrained"],
    )
    variance_data = (
        pca_variance["ImageNet pretrained"],
        pca_variance["SSS pretrained"],
    )

    for row_index, (row_label, stage_maps, stage_variances) in enumerate(
        zip(row_labels, row_data, variance_data), start=1
    ):
        label_ax = fig.add_subplot(grid[row_index, 0])
        label_ax.set_axis_off()
        label_ax.text(
            0.98, 0.5, row_label,
            ha="right", va="center",
            fontsize=14, fontweight="bold",
            transform=label_ax.transAxes,
        )

        for stage_index, stage_name in enumerate(STAGE_NAMES, start=1):
            cell = grid[row_index, stage_index].subgridspec(
                2, 1, height_ratios=(1.0, 0.11), hspace=0.015
            )
            ax = fig.add_subplot(cell[0, 0])
            ax.imshow(stage_maps[stage_name], interpolation="bilinear")
            ax.set_axis_off()

            pc1, pc2, pc3 = stage_variances[stage_name]
            variance_ax = fig.add_subplot(cell[1, 0])
            variance_ax.set_axis_off()
            variance_ax.text(
                0.5, 0.5,
                f"PC1 {pc1:.1f}%  ·  PC2 {pc2:.1f}%  ·  PC3 {pc3:.1f}%",
                ha="center", va="center", fontsize=7.6,
                transform=variance_ax.transAxes,
            )

    fig.text(
        0.5, 0.025,
        "PCA fitted independently for each encoder and stage; RGB = PC1, PC2, PC3. "
        "Variance percentages are shown below each map. Colors are not directly comparable across panels.",
        ha="center", va="center", fontsize=8.5,
    )

    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)

    print(f"\nSaved visualization: {output.resolve()}")
    print("Done.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare ImageNet- and SSS-pretrained ConvNeXt-Tiny feature maps "
            "using per-image PCA at all four stages."
        )
    )
    parser.add_argument("--image", type=str, default="/scratch2/SSS_test_split/test/images/prefix5_pt_area_57_210218064200_xtf-ch34_batch-0_ch-1_2_1_0_2.tiff")
    parser.add_argument("--mask", type=str, default="/scratch2/SSS_test_split/test/masks/prefix5_pt_area_57_210218064200_xtf-ch34_batch-0_ch-1_2_1_0_2.tiff")
    parser.add_argument(
        "--sss-checkpoint",
        default="eval/checkpoints/sss_pretraining/convnext_tiny/convnext_tiny_sss_es-p25-d0.0001-min25_img224x224_ch3_npz-data_prep-imagenet_cs1-0.01-0.99_crop0.6-1_split0.9-0.1-s42_bs256_world2_gbs512_nw16_proj2048x2x128_lr0.0001_wd0.05_sig0.02_slices128_warm5_minlr0.001_ep300_seed42_log10_cfgad0be30a07_gq05vxlq/convnext_tiny_sss_es-p25-d0.0001-min25_img224x224_ch3_npz-data_prep-imagenet_cs1-0.01-0.99_crop0.6-1_split0.9-0.1-s42_bs256_world2_gbs512_nw16_proj2048x2x128_lr0.0001_wd0.05_sig0.02_slices128_warm5_minlr0.001_ep300_seed42_log10_cfgad0be30a07_best.pt",
        help="SSS checkpoint containing encoder_state_dict and preprocessing metadata",
    )
    parser.add_argument("--output", type=str, default="eval/results/pretrained_covnext_feature_separation_comparison.png")

    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Inference device, e.g. cuda or cpu",
    )
    return parser.parse_args()



if __name__ == "__main__":
    args = parse_args()
    run_visualization(
        image_path=args.image,
        mask_path=args.mask,
        checkpoint_path=args.sss_checkpoint,
        output_path=args.output,
        device=args.device,
    )
