import numpy as np
import pytest
import torch
from torch import nn

import scripts.run_feature_separation as feature_separation
from scripts.run_feature_separation import (
    _data_config_from_checkpoint,
    _load_sss_encoder_weights,
    _read_sss_encoder_checkpoint,
)


def test_reads_sss_encoder_export_metadata_and_state_dict(tmp_path):
    checkpoint_path = tmp_path / "convnext_encoder.pt"
    state_dict = {"weight": torch.ones(2, 2), "bias": torch.zeros(2)}
    preprocessing = {
        "target_size": [256, 256],
        "input_channels": 3,
        "preprocessing": "imagenet",
        "enable_contrast_stretch": False,
        "p_low": 0.02,
        "p_high": 0.98,
    }
    torch.save(
        {
            "encoder_state_dict": state_dict,
            "model": {"name": "convnext_tiny"},
            "preprocessing": preprocessing,
            "epoch": 7,
        },
        checkpoint_path,
    )

    checkpoint = _read_sss_encoder_checkpoint(str(checkpoint_path))
    data_config = _data_config_from_checkpoint(checkpoint["preprocessing"])

    assert checkpoint["model_name"] == "convnext_tiny"
    assert checkpoint["epoch"] == 7
    assert torch.equal(checkpoint["encoder_state_dict"]["weight"], state_dict["weight"])
    assert data_config.target_size == (256, 256)
    assert data_config.enable_contrast_stretch is False
    assert (data_config.p_low, data_config.p_high) == (0.02, 0.98)


def test_reads_full_checkpoint_nested_config_and_loads_weights(tmp_path):
    checkpoint_path = tmp_path / "resnet_best.pt"
    source = nn.Linear(2, 2)
    torch.save(
        {
            "encoder_state_dict": source.state_dict(),
            "config": {
                "model": {"name": "resnet34"},
                "data": {
                    "target_size": [128, 128],
                    "input_channels": 3,
                    "preprocessing": "imagenet",
                    "enable_contrast_stretch": True,
                    "p_low": 0.01,
                    "p_high": 0.99,
                },
            },
        },
        checkpoint_path,
    )

    checkpoint = _read_sss_encoder_checkpoint(str(checkpoint_path))
    extractor = type(
        "FakeExtractor",
        (),
        {"model_name": "resnet34", "model": nn.Linear(2, 2)},
    )()
    _load_sss_encoder_weights(extractor, checkpoint)

    assert torch.equal(extractor.model.weight, source.weight)
    assert torch.equal(extractor.model.bias, source.bias)
    assert checkpoint["preprocessing"]["target_size"] == [128, 128]


def test_rejects_checkpoint_for_different_backbone(tmp_path):
    checkpoint_path = tmp_path / "convnext_encoder.pt"
    torch.save(
        {
            "encoder_state_dict": nn.Linear(2, 2).state_dict(),
            "model": {"name": "convnext_tiny"},
            "preprocessing": {
                "target_size": [224, 224],
                "input_channels": 3,
                "preprocessing": "imagenet",
                "enable_contrast_stretch": True,
                "p_low": 0.01,
                "p_high": 0.99,
            },
        },
        checkpoint_path,
    )
    checkpoint = _read_sss_encoder_checkpoint(str(checkpoint_path))
    extractor = type(
        "FakeExtractor",
        (),
        {"model_name": "resnet34", "model": nn.Linear(2, 2)},
    )()

    with pytest.raises(ValueError, match="not 'resnet34'"):
        _load_sss_encoder_weights(extractor, checkpoint)


def test_rejects_checkpoint_without_saved_preprocessing(tmp_path):
    checkpoint_path = tmp_path / "convnext_encoder.pt"
    torch.save(
        {
            "encoder_state_dict": nn.Linear(2, 2).state_dict(),
            "model": {"name": "convnext_tiny"},
        },
        checkpoint_path,
    )

    with pytest.raises(ValueError, match="missing its saved preprocessing"):
        _read_sss_encoder_checkpoint(str(checkpoint_path))


def test_benchmark_plots_sss_checkpoint_with_saved_preprocessing(tmp_path, monkeypatch):
            "preprocessing": {
                "target_size": [16, 16],
                "input_channels": 3,
                "preprocessing": "imagenet",
                "enable_contrast_stretch": False,
                "p_low": 0.03,
                "p_high": 0.97,
            },
            "epoch": 4,
        },
        checkpoint_path,
    )

    extractor_instances = []

    class FakeExtractor:
        def __init__(self, model_name, device, pretrained):
            self.model_name = model_name
            self.pretrained = pretrained
            self.model = nn.Linear(2, 2)
            extractor_instances.append(self)

        def __call__(self, image):
            return torch.ones(1, 2, 2, 2), torch.ones(1, 2), (2, 2)

    preprocessing_args = {}

    def fake_preprocess(image_path, **kwargs):
        preprocessing_args.update(kwargs)
        return np.zeros((16, 16)), torch.zeros(3, 16, 16)

    monkeypatch.setattr(feature_separation, "BackboneExtractor", FakeExtractor)
    monkeypatch.setattr(feature_separation, "preprocess_sonar_image", fake_preprocess)
    monkeypatch.setattr(
        feature_separation,
        "load_sonar_mask",
        lambda path, target_size: torch.zeros(target_size, dtype=torch.long),
    )
    monkeypatch.setattr(
        feature_separation,
        "compute_pca_feature_map",
        lambda features, out_size: np.zeros((*out_size, 3)),
    )
    monkeypatch.setattr(
        feature_separation,
        "evaluate_class_separation",
        lambda features, mask: {
            "mean_separation_distance": 0.1,
            "nearest_centroid_acc": 50.0,
        },
    )
    monkeypatch.setattr(
        feature_separation,
        "compute_representation_health",
        lambda features: {
            "effective_rank": 1.0,
            "max_rank": 2.0,
            "active_dims": 2,
            "active_dims_pct": 100.0,
        },
    )
    saved_figures = []
    monkeypatch.setattr(
        feature_separation.plt,
        "savefig",
        lambda path, **kwargs: saved_figures.append(path),
    )

    output_path = tmp_path / "feature_map.png"
    feature_separation.run_benchmark(
        "sample.tiff",
        "sample_mask.tiff",
        models=["convnext_tiny"],
        device="cpu",
        output_png=str(output_path),
        sss_checkpoint=str(checkpoint_path),
    )

    assert len(extractor_instances) == 2
    assert [extractor.pretrained for extractor in extractor_instances] == [True, False]
    assert torch.equal(extractor_instances[1].model.weight, source.weight)
    assert preprocessing_args["target_size"] == (16, 16)
    assert preprocessing_args["enable_contrast_stretch"] is False
    assert preprocessing_args["p_low"] == 0.03
    assert saved_figures == [str(output_path)]
