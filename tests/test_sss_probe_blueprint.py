"""
Unit tests verifying the sss_probe blueprint: dataset, models, probe, trainer, checkpointing, and metrics.
"""

import os
import pytest
import torch
import numpy as np
from torch.utils.data import TensorDataset

import sss_probe
from sss_probe.config import SSSDataConfig, LinearProbeConfig
from sss_probe.probe import DenseLinearProbe, GlobalLinearProbe
from sss_probe.metrics import (
    compute_pca_feature_map,
    evaluate_class_separation,
    compute_segmentation_metrics,
    compute_representation_health,
)
from sss_probe.trainer import DenseProbeTrainer
from scripts.train_lejepa import compute_lejepa_losses, extract_global_embedding
from lejepa.multivariate import SlicingUnivariateTest
from lejepa.univariate import EppsPulley


def test_config_initialization():
    cfg = SSSDataConfig()
    assert cfg.train_ratio == 0.10
    assert cfg.val_ratio == 0.05
    assert cfg.test_ratio == 0.85
    assert sss_probe.ACOUSTIC_CLASSES == {
        0: "Ripples",
        1: "Maerl",
        2: "Rocks",
        3: "Mud",
    }
    assert len(sss_probe.ACOUSTIC_CLASSES) == 4
    assert "resnet34" in sss_probe.SUPPORTED_BACKBONES
    assert "convnext_tiny" in sss_probe.SUPPORTED_BACKBONES
    assert "lejepa_vits16" in sss_probe.SUPPORTED_BACKBONES
    assert "benthic_dino" in sss_probe.SUPPORTED_BACKBONES
    benthic = sss_probe.SUPPORTED_BACKBONES["benthic_dino"]
    assert benthic.family == "benthic_dino"
    assert benthic.feature_dim == 768


def test_lejepa_loss_has_zero_invariance_for_identical_views_and_sigreg_gradients():
    projections = torch.randn(1, 8, 4, requires_grad=True)
    identical_views = projections.expand(2, -1, -1)

    def sigreg(samples):
        return samples.square().mean()

    total, invariance, regularization = compute_lejepa_losses(
        identical_views,
        sigreg,
        lambda_sigreg=0.2,
    )

    assert torch.allclose(invariance, torch.zeros_like(invariance))
    assert regularization > 0
    assert torch.allclose(total, 0.2 * regularization)
    total.backward()
    assert projections.grad is not None
    assert torch.isfinite(projections.grad).all()


def test_extract_global_embedding_supports_lejepa_dict_and_token_outputs():
    latent = torch.randn(3, 5)
    assert torch.equal(extract_global_embedding({"latent": latent}), latent)

    tokens = torch.randn(3, 7, 5)
    assert torch.equal(
        extract_global_embedding({"last_hidden_state": tokens}), tokens[:, 0]
    )


def test_lejepa_sigreg_objective_has_finite_gradients():
    projections = torch.randn(2, 8, 4, requires_grad=True)
    sigreg = SlicingUnivariateTest(EppsPulley(), num_slices=8)
    total, _, _ = compute_lejepa_losses(projections, sigreg, lambda_sigreg=0.02)

    total.backward()

    assert torch.isfinite(total)
    assert projections.grad is not None
    assert torch.isfinite(projections.grad).all()


def test_benthic_preprocessing_shape(tmp_path):
    from sss_probe.dataset import preprocess_sonar_image
    from PIL import Image

    source = tmp_path / "sonar.tiff"
    Image.fromarray(np.full((256, 256), 127, dtype=np.uint8), mode="L").save(source)

    _, imagenet_tensor = preprocess_sonar_image(
        str(source), input_channels=3, preprocessing="imagenet", enable_contrast_stretch=False
    )
    _, benthic_tensor = preprocess_sonar_image(
        str(source), input_channels=1, preprocessing="benthic", enable_contrast_stretch=False
    )

    assert imagenet_tensor.shape == (3, 224, 224)
    assert benthic_tensor.shape == (1, 224, 224)


def test_dense_linear_probe_forward():
    B, D, H_g, W_g = 2, 384, 14, 14
    spatial_feats = torch.randn(B, D, H_g, W_g)
    
    probe = DenseLinearProbe(in_channels=D, num_classes=4, norm_type="batchnorm")
    logits = probe(spatial_feats, out_size=(224, 224))

    assert logits.shape == (B, 4, 224, 224), f"Expected [2, 4, 224, 224], got {logits.shape}"
    assert probe.classifier.weight.shape == (4, D, 1, 1)


def test_global_linear_probe_forward():
    B, D = 4, 768
    global_feats = torch.randn(B, D)
    
    probe = GlobalLinearProbe(in_features=D, num_classes=4)
    logits = probe(global_feats)
    assert logits.shape == (B, 4)


def test_pca_feature_map_computation():
    D, H_g, W_g = 512, 7, 7
    spatial_feats = torch.randn(1, D, H_g, W_g)
    
    pca_img = compute_pca_feature_map(spatial_feats, out_size=(224, 224))
    assert pca_img.shape == (224, 224, 3)
    assert pca_img.min() >= 0.0 and pca_img.max() <= 1.0


def test_segmentation_metrics():
    gt = np.array([[0, 0, 1, 1], [2, 3, 3, 0]])
    pred = np.array([[0, 1, 1, 1], [2, 2, 3, 0]])

    metrics = compute_segmentation_metrics(pred, gt, num_classes=4)
    assert metrics["pixel_accuracy"] == 6 / 8
    assert metrics["precision_class_0"] == 1.0
    assert metrics["recall_class_0"] == 2 / 3
    assert metrics["precision_class_1"] == 2 / 3
    assert metrics["recall_class_1"] == 1.0
    assert metrics["support_class_2"] == 1
    assert metrics["predicted_support_class_2"] == 2
    assert metrics["macro_f1"] == metrics["mDice"]
    assert metrics["macro_precision"] == pytest.approx((1 + 2 / 3 + 1 / 2 + 1) / 4)
    assert metrics["macro_recall"] == pytest.approx((2 / 3 + 1 + 1 + 1 / 2) / 4)


def test_dense_probe_trainer_fit_and_checkpoint(tmp_path):
    device = "cpu"
    probe = DenseLinearProbe(in_channels=64, num_classes=4, norm_type="batchnorm")
    cfg = LinearProbeConfig(epochs=3, batch_size=4, device=device)

    trainer = DenseProbeTrainer(probe, config=cfg)
    
    # Dummy cached feature maps
    N, D, H_g, W_g = 8, 64, 7, 7
    train_feats = torch.randn(N, D, H_g, W_g)
    train_masks = torch.randint(0, 4, (N, 224, 224), dtype=torch.long)
    val_feats = torch.randn(4, D, H_g, W_g)
    val_masks = torch.randint(0, 4, (4, 224, 224), dtype=torch.long)

    history = trainer.fit(train_feats, train_masks, val_feats, val_masks)
    assert "train_loss" in history
    assert "val_miou" in history
    assert len(history["train_loss"]) == 3
    assert history["best_epoch"] >= 1

    # Checkpoint persistence test
    ckpt_file = os.path.join(tmp_path, "probe_test.pt")
    trainer.save_checkpoint(ckpt_file, extra_info={"test_key": 42})
    assert os.path.exists(ckpt_file)

    # Checkpoint loading test
    new_probe = DenseLinearProbe(in_channels=64, num_classes=4, norm_type="batchnorm")
    new_trainer = DenseProbeTrainer(new_probe, config=cfg)
    loaded = new_trainer.load_checkpoint(ckpt_file)
    assert loaded["extra_info"]["test_key"] == 42

    # Prediction test
    pred = trainer.predict_mask(train_feats[0], out_size=(224, 224))
    assert pred.shape == (224, 224)


def test_dense_probe_trainer_accepts_feature_datasets():
    probe = DenseLinearProbe(in_channels=8, num_classes=4, norm_type="none")
    cfg = LinearProbeConfig(
        epochs=1,
        batch_size=2,
        device="cpu",
        use_class_weights=False,
        lr_scheduler="none",
    )
    trainer = DenseProbeTrainer(probe, config=cfg)
    train_dataset = TensorDataset(
        torch.randn(4, 8, 2, 2),
        torch.randint(0, 4, (4, 8, 8), dtype=torch.long),
    )
    val_dataset = TensorDataset(
        torch.randn(2, 8, 2, 2),
        torch.randint(0, 4, (2, 8, 8), dtype=torch.long),
    )

    history = trainer.fit(train_dataset, val_features=val_dataset)
    metrics = trainer.evaluate(val_dataset)

    assert len(history["train_loss"]) == 1
    assert 0.0 <= metrics["mIoU"] <= 1.0
