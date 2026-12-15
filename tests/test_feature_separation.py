import numpy as np
import pytest
import torch
from torch import nn

import scripts.run_feature_separation as feature_separation
from scripts.run_feature_separation import (
    _compute_convnext_pca_feature_map,
    _data_config_from_checkpoint,
    _fit_convnext_pca,
    _load_sss_encoder_weights,
    _read_sss_encoder_checkpoint,
    _select_convnext_pca_fit_images,
)


def _preprocessing():
    return {
        "target_size": [16, 16],
        "input_channels": 3,
        "preprocessing": "imagenet",
        "enable_contrast_stretch": False,
        "p_low": 0.02,
        "p_high": 0.98,
    }


def test_reads_sss_encoder_export_metadata_and_state_dict(tmp_path):
    checkpoint_path = tmp_path / "convnext_encoder.pt"
    state_dict = {"weight": torch.ones(2, 2), "bias": torch.zeros(2)}
    preprocessing = {
        **_preprocessing(),
        "target_size": [256, 256],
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
    assert checkpoint["path"] == str(checkpoint_path.resolve())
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
                    **_preprocessing(),
                    "target_size": [128, 128],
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
            "preprocessing": _preprocessing(),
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


def test_convnext_pca_uses_whitened_transform_and_sigmoid_map():
    rng = np.random.default_rng(42)
    fit_features = rng.normal(size=(80, 8)).astype(np.float32)
    pca_state = _fit_convnext_pca(fit_features)

    feature_map = torch.from_numpy(
        rng.normal(size=(1, 8, 4, 4)).astype(np.float32)
    )
    visualization = _compute_convnext_pca_feature_map(
        feature_map,
        pca_state,
        out_size=(16, 16),
    )

    assert pca_state["pca"].whiten is True
    assert visualization.shape == (16, 16, 3)
    assert visualization.dtype == np.uint8


def test_convnext_pca_fit_samples_checkpoint_train_split_evenly(tmp_path):
    train_ids = ["tile0", "tile1", "tile2", "tile3", "tile4"]
    for tile_id in train_ids:
        (tmp_path / f"{tile_id}.npz").touch()
    checkpoint = {
        "preprocessing": {
            "root": str(tmp_path),
            "image_extension": ".npz",
            "resolved_split_ids": {"train": train_ids, "validation": []},
        }
    }

    paths, source = _select_convnext_pca_fit_images(
        "eval.tiff",
        checkpoint,
        pca_fit_images=None,
        pca_fit_samples=3,
    )

    assert [path.name for path in paths] == ["tile0.npz", "tile1.npz", "tile3.npz"]
    assert "checkpoint training split" in source


def test_benchmark_plots_sss_checkpoint_with_convnext_last_stage(
    tmp_path, monkeypatch, capsys
):
    checkpoint_path = tmp_path / "convnext_best.pt"
    source = nn.Linear(2, 2)
    torch.save(
        {
            "encoder_state_dict": source.state_dict(),
            "model": {"name": "convnext_tiny"},
            "preprocessing": _preprocessing(),
            "epoch": 4,
        },
        checkpoint_path,
    )
    fit_image = tmp_path / "fit.tiff"
    fit_image.touch()

    extractor_instances = []
    feature_map = torch.tensor(
        [
            [
                [[0.0, 1.0], [0.0, 1.0]],
                [[0.0, 0.0], [1.0, 1.0]],
                [[0.0, 1.0], [1.0, 0.0]],
            ]
        ]
    )

    class FakeExtractor:
        def __init__(self, model_name, device, pretrained):
            self.model_name = model_name
            self.pretrained = pretrained
            self.model = nn.Linear(2, 2)
            extractor_instances.append(self)

        def __call__(self, images):
            return (
                feature_map.repeat(images.shape[0], 1, 1, 1),
                torch.ones(images.shape[0], 3),
                (2, 2),
            )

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
        pca_fit_images=[str(fit_image)],
    )

    output = capsys.readouterr().out
    assert f"Loaded SSS encoder weights from: {checkpoint_path.resolve()}" in output
    assert len(extractor_instances) == 2
    assert [extractor.pretrained for extractor in extractor_instances] == [True, False]
    assert torch.equal(extractor_instances[1].model.weight, source.weight)
    assert preprocessing_args["target_size"] == (16, 16)
    assert preprocessing_args["enable_contrast_stretch"] is False
    assert saved_figures == [str(output_path)]
