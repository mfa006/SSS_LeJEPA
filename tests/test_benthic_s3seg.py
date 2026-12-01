import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sss_probe.benthic_s3seg import (
    PixelLinearProbe,
    _compute_s3seg_metrics,
    _downsample_masks,
    _evaluate_split,
    _extract_full_features_to_memmap,
    _fit_linear_probes,
    _make_original_linear_probe,
    _upsample_decision_scores,
    run_benthic_s3seg_benchmark,
)


def test_downsample_masks_matches_benthic_s3seg_center_sampling():
    mask = np.arange(16, dtype=np.uint8).reshape(1, 4, 4)

    downsampled = _downsample_masks(mask, 2, 2)

    np.testing.assert_array_equal(downsampled, [[[5, 7], [13, 15]]])


def test_extract_full_features_keeps_every_grid_location(tmp_path):
    class TinyDataset:
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return {
                "image": torch.full((1, 4, 4), float(index)),
                "mask": torch.arange(16, dtype=torch.long).reshape(4, 4) % 4,
            }

    def fake_inference(
        _model,
        images,
        device,
        normalize,
        return_tensors,
        include_embeddings,
        feature_indices,
    ):
        assert normalize is False
        assert return_tensors is True
        assert include_embeddings is False
        assert feature_indices == (4,)
        values = images.mean(dim=(1, 2, 3)).reshape(-1, 1, 1, 1)
        grid = torch.arange(4, dtype=images.dtype).reshape(1, 1, 2, 2)
        features = (values + grid).expand(len(images), 2, 2, 2)
        return None, None, [features]

    features, labels = _extract_full_features_to_memmap(
        model=None,
        dataset=TinyDataset(),
        inference_fn=fake_inference,
        device=torch.device("cpu"),
        batch_size=2,
        num_workers=0,
        stage_indices=(4,),
        scratch_dir=str(tmp_path),
        work_dir=str(tmp_path),
    )

    assert features[4].shape == (3, 4, 2)
    assert labels[4].shape == (3, 4)
    np.testing.assert_array_equal(labels[4][0], [1, 3, 1, 3])
    np.testing.assert_array_equal(features[4][0, :, 0], [0, 1, 2, 3])


def test_full_feature_extraction_fails_before_writing_without_scratch_space(
    tmp_path, monkeypatch
):
    class TinyDataset:
        def __len__(self):
            return 1

        def __getitem__(self, _index):
            return {
                "image": torch.zeros((1, 4, 4)),
                "mask": torch.zeros((4, 4), dtype=torch.long),
            }

    def fake_inference(*_args, **_kwargs):
        return None, None, [torch.zeros((1, 2, 2, 2))]

    monkeypatch.setattr(
        "sss_probe.benthic_s3seg.shutil.disk_usage",
        lambda _path: SimpleNamespace(free=0),
    )
    with pytest.raises(OSError, match="needs a disk-backed float32 feature matrix"):
        _extract_full_features_to_memmap(
            model=None,
            dataset=TinyDataset(),
            inference_fn=fake_inference,
            device=torch.device("cpu"),
            batch_size=1,
            num_workers=0,
            stage_indices=(4,),
            scratch_dir=str(tmp_path),
            work_dir=str(tmp_path),
        )


def test_original_sklearn_probe_uses_notebook_estimator_settings():
    probe = _make_original_linear_probe(seed=42)

    assert isinstance(probe, Pipeline)
    assert isinstance(probe.named_steps["standard_scaler"], StandardScaler)
    estimator = probe.named_steps["sgd_classifier"]
    assert isinstance(estimator, SGDClassifier)
    assert estimator.loss == "log_loss"
    assert estimator.penalty == "l2"
    assert estimator.alpha == 1e-4
    assert estimator.max_iter == 1000
    assert estimator.tol == 1e-3
    assert estimator.early_stopping is True
    assert estimator.validation_fraction == 0.1
    assert estimator.class_weight == "balanced"
    assert estimator.random_state == 42
    assert estimator.n_jobs == -1


def test_fit_linear_probes_trains_sklearn_on_all_grid_locations():
    rng = np.random.default_rng(42)
    features = {4: rng.normal(size=(20, 4, 3)).astype(np.float32)}
    labels = {
        4: np.tile(np.array([0, 1, 2, 3], dtype=np.uint8), (20, 1))
    }

    probes, summaries = _fit_linear_probes(
        feature_stores=features,
        label_stores=labels,
        n_train_tiles=20,
        few_shot=(1.0,),
        seed=42,
    )

    probe = probes[(4, 1.0)]
    assert isinstance(probe, Pipeline)
    assert summaries[(4, 1.0)]["training_locations"] == 80
    assert summaries[(4, 1.0)]["feature_channels"] == 3
    assert summaries[(4, 1.0)]["estimator"] == "StandardScaler + SGDClassifier"
    assert probe.predict(features[4].reshape(-1, 3)).shape == (80,)


def test_s3seg_iou_counts_feature_grid_cells_not_source_pixels():
    metrics = _compute_s3seg_metrics(
        predictions=np.zeros((1, 2, 2), dtype=np.uint8),
        truth=np.array([[[0, 1], [2, 3]]], dtype=np.uint8),
        num_classes=4,
    )

    assert metrics["pixel_accuracy"] == 0.25
    assert metrics["mIoU"] == 0.0625
    assert metrics["iou_class_0"] == 0.25
    assert metrics["iou_class_1"] == 0.0
    assert [metrics[f"support_class_{i}"] for i in range(4)] == [1, 1, 1, 1]


def test_pixel_probe_upsamples_logits_before_argmax():
    probe = PixelLinearProbe(feature_dim=1, num_classes=2)
    with torch.no_grad():
        probe.feature_mean.zero_()
        probe.feature_scale.fill_(1.0)
        probe.linear.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        probe.linear.bias.zero_()
    features = torch.tensor([[[[2.0, -2.0], [-2.0, 2.0]]]])
    logits = probe.forward_logits(features, out_size=(4, 4))
    prediction = logits.argmax(dim=1)[0]

    assert logits.shape == (1, 2, 4, 4)
    assert logits[0, 0, 0, 1].item() == 1.0
    assert prediction[0, 0].item() == 0
    assert prediction[0, 3].item() == 1
    assert prediction[3, 0].item() == 1
    assert prediction[3, 3].item() == 0


def test_display_map_bilinearly_resizes_scores_before_argmax():
    scores = np.array(
        [
            [10.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    prediction = _upsample_decision_scores(
        scores,
        classes=np.array([0, 1]),
        grid_shape=(2, 2),
        output_shape=(4, 4),
    )

    assert prediction.shape == (4, 4)
    assert prediction[2, 0] == 0
    assert prediction[3, 0] == 1


def test_evaluate_split_predicts_each_native_grid_location():
    class TinyDataset:
        def __len__(self):
            return 1

        def __getitem__(self, _index):
            mask = torch.tensor(
                [
                    [0, 0, 1, 1],
                    [0, 0, 1, 1],
                    [2, 2, 3, 3],
                    [2, 2, 3, 3],
                ]
            )
            return {"image": torch.zeros((1, 4, 4)), "mask": mask}

    class ConstantClassifier:
        def predict(self, features):
            assert features.shape == (4, 3)
            return np.zeros(len(features), dtype=np.uint8)

    def fake_inference(
        _model,
        images,
        device,
        normalize,
        return_tensors,
        include_embeddings,
        feature_indices,
    ):
        assert feature_indices == (4,)
        features = torch.zeros((len(images), 3, 2, 2), dtype=torch.float32)
        return None, None, [features]

    records = _evaluate_split(
        model=None,
        dataset=TinyDataset(),
        split_name="test",
        classifiers={(4, 1.0): ConstantClassifier()},
        inference_fn=fake_inference,
        report_fn=lambda *_args, **_kwargs: ("report", None),
        device=torch.device("cpu"),
        batch_size=1,
        num_workers=0,
        stage_indices=(4,),
    )

    assert records[0]["method"] == "sklearn_sgd_log_loss"
    assert records[0]["metric_unit"] == "feature_grid_cell"
    assert records[0]["grid_height"] == 2
    assert records[0]["grid_width"] == 2
    assert records[0]["pixel_accuracy"] == 0.25
    assert records[0]["mIoU"] == 0.0625


def test_benthic_benchmark_writes_original_probe_artifacts(tmp_path, monkeypatch):
    class TinyDataset:
        config = SimpleNamespace(benthic_mean=0.5, benthic_std=0.25)

        def __len__(self):
            return 20

        def __getitem__(self, index):
            mask = torch.tensor(
                [
                    [0, 0, 1, 1],
                    [0, 0, 1, 1],
                    [2, 2, 3, 3],
                    [2, 2, 3, 3],
                ]
            )
            return {
                "image": torch.full((1, 4, 4), index / 20, dtype=torch.float32),
                "mask": mask,
                "filename": f"tile_{index}.tiff",
            }

    def fake_inference(
        _model,
        images,
        device,
        normalize,
        return_tensors,
        include_embeddings,
        feature_indices,
    ):
        assert normalize is False
        assert return_tensors is True
        assert include_embeddings is False
        assert feature_indices == (4,)
        images = images.to(device)
        base = images.mean(dim=(2, 3), keepdim=True)
        pattern = torch.arange(4, device=device, dtype=images.dtype).reshape(1, 1, 2, 2)
        pattern = pattern.expand(len(images), -1, -1, -1) / 4
        features = torch.cat(
            (base.expand(-1, -1, 2, 2), base + pattern, pattern), dim=1
        )
        return None, None, [features]

    def fake_report(y_true, y_pred, labels):
        counts = np.asarray([(y_true == label).sum() for label in labels])
        zeros = np.zeros(len(labels))
        return "test report", (None, zeros, zeros, zeros, zeros, counts)

    monkeypatch.setattr(
        "sss_probe.benthic_s3seg._benthic_utils",
        lambda: SimpleNamespace(
            run_inference=fake_inference,
            generate_evaluation_report=fake_report,
        ),
    )
    result = run_benthic_s3seg_benchmark(
        model=torch.nn.Identity(),
        train_dataset=TinyDataset(),
        val_dataset=TinyDataset(),
        test_dataset=TinyDataset(),
        device="cpu",
        results_dir=str(tmp_path / "results"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        config_file="test.yaml",
        batch_size=4,
        few_shot=(1.0,),
        scratch_dir=str(tmp_path / "scratch"),
        num_workers=0,
    )

    result_dir = tmp_path / "results"
    assert result["test_metrics"]["split"] == "test"
    assert result["history"]["training_locations"] == 80
    assert (result_dir / "benthic_dino_linear_probe.json").is_file()
    assert (result_dir / "benthic_dino_metrics.json").is_file()
    assert (result_dir / "benthic_dino_test_predictions.png").is_file()
    assert (
        tmp_path / "checkpoints" / "benthic_dino_linear_probe.joblib"
    ).is_file()
    with (result_dir / "benthic_dino_metrics.json").open() as metrics_file:
        metrics = json.load(metrics_file)
    assert metrics["classifier_fit"]["estimator"] == "StandardScaler + SGDClassifier"
    assert metrics["test_metrics"]["method"] == "sklearn_sgd_log_loss"
