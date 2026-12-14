#!/usr/bin/env python3
"""
Unsupervised Feature Separation & PCA Benchmark for Side-Scan Sonar (SSS).
Evaluates raw pretrained and optional SSS-pretrained backbone features WITHOUT
any linear probing, using final-layer spatial features for PCA visualization.
"""

import os
import sys
# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import inspect
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from sss_probe.config import SSSDataConfig, SUPPORTED_BACKBONES
from sss_probe.dataset import preprocess_sonar_image, load_sonar_mask
from sss_probe.backbones import BackboneExtractor
from sss_probe.metrics import (
    compute_pca_feature_map,
    evaluate_class_separation,
    compute_representation_health,
)


def _read_sss_encoder_checkpoint(checkpoint_path: str) -> Dict[str, Any]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"SSS encoder checkpoint not found: {path}")

    load_kwargs = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    checkpoint = torch.load(path, **load_kwargs)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Invalid SSS encoder checkpoint: {path}")

    state_dict = checkpoint.get("encoder_state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError(
            f"Checkpoint does not contain 'encoder_state_dict': {path}"
        )

    run_config = checkpoint.get("config")
    model_config = checkpoint.get("model")
    if not isinstance(model_config, Mapping) and isinstance(run_config, Mapping):
        model_config = run_config.get("model")
    if not isinstance(model_config, Mapping) or not model_config.get("name"):
        raise ValueError(f"Checkpoint is missing its model name: {path}")
    model_name = str(model_config["name"])
    if (
        model_name not in SUPPORTED_BACKBONES
        or SUPPORTED_BACKBONES[model_name].family not in ("vit", "resnet", "convnext")
    ):
        raise ValueError(
            f"Checkpoint model '{model_name}' is not supported by feature extraction"
        )

    preprocessing = checkpoint.get("preprocessing")
    if not isinstance(preprocessing, Mapping) and isinstance(run_config, Mapping):
        data_config = run_config.get("data")
        preprocessing = data_config if isinstance(data_config, Mapping) else {}
    if not isinstance(preprocessing, Mapping):
        raise ValueError(
            f"Checkpoint is missing its saved preprocessing configuration: {path}"
        )
    required_preprocessing = {
        "target_size",
        "input_channels",
        "preprocessing",
        "enable_contrast_stretch",
        "p_low",
        "p_high",
    }
    missing_preprocessing = required_preprocessing.difference(preprocessing)
    if missing_preprocessing:
        missing = ", ".join(sorted(missing_preprocessing))
        raise ValueError(
            f"Checkpoint preprocessing configuration is missing {missing}: {path}"
        )

    return {
        "model_name": model_name,
        "encoder_state_dict": state_dict,
        "preprocessing": dict(preprocessing),
        "epoch": checkpoint.get("epoch"),
    }


def _load_sss_encoder_weights(extractor, checkpoint: Mapping[str, Any]) -> None:
    if extractor.model_name != checkpoint["model_name"]:
        raise ValueError(
            f"SSS checkpoint is for '{checkpoint['model_name']}', "
            f"not '{extractor.model_name}'"
        )
    extractor.model.load_state_dict(checkpoint["encoder_state_dict"], strict=True)
    extractor.model.eval()


def _data_config_from_checkpoint(preprocessing: Mapping[str, Any]) -> SSSDataConfig:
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


def run_benchmark(
    image_path: str,
    mask_path: str,
    models: List[str] = ["lejepa_vits16", "resnet34", "convnext_tiny"],
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_png: str = "eval/results/feature_separation_comparison.png",
    sss_checkpoint: Optional[str] = None,
):
    selected_models = list(models)
    checkpoint = (
        _read_sss_encoder_checkpoint(sss_checkpoint)
        if sss_checkpoint is not None
        else None
    )
    if checkpoint is not None:
        sss_model_name = checkpoint["model_name"]
        if sss_model_name not in selected_models:
            selected_models.append(sss_model_name)
        cfg = _data_config_from_checkpoint(checkpoint["preprocessing"])
    else:
        cfg = SSSDataConfig()

    gpu_name = torch.cuda.get_device_name(device) if "cuda" in str(device) and torch.cuda.is_available() else "CPU"
    print("=" * 70)
    print(" SSS FEATURE SEPARATION BENCHMARK (LAST-LAYER SPATIAL FEATURES)")
    print("=" * 70)
    print(f"Sample Tile:      {os.path.basename(image_path)}")
    print(f"Inference Device: {device} ({gpu_name})")
    print(f"Models:           {selected_models}")
    if checkpoint is not None:
        print(
            f"SSS checkpoint:   {sss_checkpoint} "
            f"(model={checkpoint['model_name']}, epoch={checkpoint['epoch']})"
        )
    print()

    pil_img, img_tensor = preprocess_sonar_image(
        image_path,
        target_size=cfg.target_size,
        enable_contrast_stretch=cfg.enable_contrast_stretch,
        p_low=cfg.p_low,
        p_high=cfg.p_high,
        input_channels=cfg.input_channels,
        preprocessing=cfg.preprocessing,
        benthic_mean=cfg.benthic_mean,
        benthic_std=cfg.benthic_std,
    )
    img_tensor = img_tensor.unsqueeze(0).to(device)
    mask_tensor = load_sonar_mask(mask_path, target_size=cfg.target_size)

    feature_sources = [(name, name, None) for name in selected_models]
    if checkpoint is not None:
        feature_sources.append(
            (f"{checkpoint['model_name']} (SSS)", checkpoint["model_name"], checkpoint)
        )

    pca_maps = {}
    metrics_summary = {}

    for label, model_name, sss_model in feature_sources:
        print(f"--> Extracting features with '{label}'...")
        extractor = BackboneExtractor(
            model_name,
            device=device,
            pretrained=sss_model is None,
        )
        if sss_model is not None:
            _load_sss_encoder_weights(extractor, sss_model)
        
        with torch.no_grad():
            spatial_feats, global_feat, grid_sz = extractor(img_tensor)
        if spatial_feats is None:
            raise RuntimeError(
                f"Backbone '{model_name}' did not return spatial last-layer features"
            )

        # 1. Top-3 PCA heatmap of the final spatial feature map.
        pca_map = compute_pca_feature_map(spatial_feats.cpu(), out_size=cfg.target_size)
        pca_maps[label] = pca_map

        # 2. Inter-class separation
        sep = evaluate_class_separation(spatial_feats.cpu(), mask_tensor)

        # 3. Representation health
        health = compute_representation_health(spatial_feats.cpu())

        metrics_summary[label] = {**sep, **health, "grid_size": grid_sz}

        print(f"    Grid Size:          {grid_sz}")
        print(f"    Effective Rank:     {health['effective_rank']:.2f} / {health['max_rank']:.0f}")
        print(f"    Active Dimensions:  {health['active_dims']} ({health['active_dims_pct']:.1f}%)")
        print(f"    Mean Separation:    {sep['mean_separation_distance']:.4f} (Cosine Distance)")
        print(f"    Nearest-Centroid:   {sep['nearest_centroid_acc']:.2f}%\n")

    # Plot comparison
    n_cols = 2 + len(feature_sources)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.8 * n_cols, 3.6))

    axes[0].imshow(pil_img, cmap="copper")
    axes[0].set_title(f"Input SSS Tile\n({os.path.basename(image_path)})", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(mask_tensor.numpy(), cmap="tab10", vmin=0, vmax=3)
    axes[1].set_title("Ground Truth Mask", fontsize=9)
    axes[1].axis("off")

    for i, (label, _, _) in enumerate(feature_sources):
        axes[2 + i].imshow(pca_maps[label])
        acc = metrics_summary[label]["nearest_centroid_acc"]
        axes[2 + i].set_title(f"{label.upper()} PCA\n(Sep Acc: {acc:.1f}%)", fontsize=9)
        axes[2 + i].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png), exist_ok=True)
    plt.savefig(output_png, dpi=200, bbox_inches="tight")
    print(f"Saved visual comparison figure to: {output_png}")
    plt.close()

    print("=" * 70)
    print(" BENCHMARK COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate raw and optionally SSS-pretrained features on an SSS tile."
    )
    parser.add_argument("--image", type=str, default="/scratch2/SSS_test_split/test/images/prefix5_pt_area_57_210218064200_xtf-ch34_batch-0_ch-1_2_1_0_2.tiff")
    parser.add_argument("--mask", type=str, default="/scratch2/SSS_test_split/test/masks/prefix5_pt_area_57_210218064200_xtf-ch34_batch-0_ch-1_2_1_0_2.tiff")
    parser.add_argument("--models", nargs="+", default=["convnext_tiny"],help="List of models to evaluate. Options: 'lejepa_vits16', 'resnet34', 'convnext_tiny'")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=str, default="eval/results/pretrained_covnext_feature_separation_comparison.png")
    parser.add_argument(
        "--sss-checkpoint",
        type=str,
        default="eval/checkpoints/sss_pretraining/convnext_tiny/convnext_tiny_sss_es-p25-d0.0001-min25_img224x224_ch3_npz-data_prep-imagenet_cs1-0.01-0.99_crop0.6-1_split0.9-0.1-s42_bs256_world2_gbs512_nw16_proj2048x2x128_lr0.0001_wd0.05_sig0.02_slices128_warm5_minlr0.001_ep300_seed42_log10_cfgad0be30a07_gq05vxlq/convnext_tiny_sss_es-p25-d0.0001-min25_img224x224_ch3_npz-data_prep-imagenet_cs1-0.01-0.99_crop0.6-1_split0.9-0.1-s42_bs256_world2_gbs512_nw16_proj2048x2x128_lr0.0001_wd0.05_sig0.02_slices128_warm5_minlr0.001_ep300_seed42_log10_cfgad0be30a07_best.pt",
        # default="eval/checkpoints/sss_pretraining/lejepa_vits16/lejepa_vits16_sss_es-p25-d0.0001-min25_img224x224_ch3_npz-data_prep-imagenet_cs1-0.01-0.99_crop0.6-1_split0.9-0.1-s42_bs512_world1_gbs512_nw16_proj2048x2x128_lr0.0001_wd0.05_sig0.02_slices128_warm5_minlr0.001_ep300_seed42_log10_cfg734bbf4344_iylz6rno/lejepa_vits16_sss_es-p25-d0.0001-min25_img224x224_ch3_npz-data_prep-imagenet_cs1-0.01-0.99_crop0.6-1_split0.9-0.1-s42_bs512_world1_gbs512_nw16_proj2048x2x128_lr0.0001_wd0.05_sig0.02_slices128_warm5_minlr0.001_ep300_seed42_log10_cfg734bbf4344_best.pt",
        help="SSS encoder checkpoint (*_encoder.pt, *_best.pt, or *_latest.pt)",
    )
    args = parser.parse_args()

    run_benchmark(
        args.image,
        args.mask,
        args.models,
        args.device,
        args.output,
        sss_checkpoint=args.sss_checkpoint,
    )
