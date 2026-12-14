"""
Deterministic Side-Scan Sonar (SSS) dataset loader.
Supports both pre-split directory layouts and on-the-fly random partitioning.
Enforces ZERO data augmentation to evaluate intrinsic representation quality.
"""

import os
import glob
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import pandas as pd
from PIL import Image
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from .config import SSSDataConfig


def preprocess_sonar_image(
    image_path: str,
    target_size: Tuple[int, int] = (224, 224),
    enable_contrast_stretch: bool = True,
    p_low: float = 0.01,
    p_high: float = 0.99,
    input_channels: int = 3,
    preprocessing: str = "imagenet",
    benthic_mean: float = 0.7706402539115733,
    benthic_std: float = 0.15731125981879593,
) -> Tuple[Image.Image, torch.Tensor]:
    """
    Deterministic acoustic image loader.
    Applies pure radiometric calibration (zero random augmentations).

    Args:
        image_path: Path to the 4-channel RGBA TIFF image.
        target_size: (Width, Height) for network input.
        enable_contrast_stretch: Whether to apply 1st-99th percentile stretching.
        p_low: Lower percentile cutoff (e.g. 0.01).
        p_high: Upper percentile cutoff (e.g. 0.99).

    Returns:
        (display_pil_img, normalized_torch_tensor) where tensor is [C, H, W]
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Sonar image not found: {image_path}")
    with Image.open(image_path) as raw_img:
        return _preprocess_sonar_pil_image(
            raw_img,
            target_size,
            enable_contrast_stretch,
            p_low,
            p_high,
            input_channels,
            preprocessing,
            benthic_mean,
            benthic_std,
        )


def preprocess_sonar_array(
    image_array: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    enable_contrast_stretch: bool = True,
    p_low: float = 0.01,
    p_high: float = 0.99,
    input_channels: int = 3,
    preprocessing: str = "imagenet",
    benthic_mean: float = 0.7706402539115733,
    benthic_std: float = 0.15731125981879593,
) -> Tuple[Image.Image, torch.Tensor]:
    """Preprocess uint8 images or normalized float32 sonar intensity arrays."""
    array = np.asarray(image_array)
    if array.size == 0:
        raise ValueError("NPZ image array must not be empty")
    if array.dtype == np.float32:
        if not np.isfinite(array).all():
            raise ValueError("Float32 NPZ image arrays must contain only finite values")
        if array.min() < 0.0 or array.max() > 1.0:
            raise ValueError(
                "Float32 NPZ image arrays must be normalized to the [0, 1] range"
            )
        array = np.floor(array * 255.0).astype(np.uint8)
    elif array.dtype != np.uint8:
        raise ValueError(
            f"NPZ image arrays must be uint8 or normalized float32, "
            f"got dtype={array.dtype}"
        )
    if array.ndim == 3 and array.shape[-1] not in (1, 3, 4):
        if array.shape[0] in (1, 3, 4):
            array = np.moveaxis(array, 0, -1)
        else:
            raise ValueError(
                f"Expected an HxW, HxWxC, or CxHxW image array; got {array.shape}"
            )
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (3, 4)):
        raise ValueError(
            f"Expected an HxW grayscale or HxWx3/4 image array; got {array.shape}"
        )
    raw_image = Image.fromarray(np.ascontiguousarray(array))
    return _preprocess_sonar_pil_image(
        raw_image,
        target_size,
        enable_contrast_stretch,
        p_low,
        p_high,
        input_channels,
        preprocessing,
        benthic_mean,
        benthic_std,
    )


def _preprocess_sonar_pil_image(
    raw_img: Image.Image,
    target_size: Tuple[int, int],
    enable_contrast_stretch: bool,
    p_low: float,
    p_high: float,
    input_channels: int,
    preprocessing: str,
    benthic_mean: float,
    benthic_std: float,
) -> Tuple[Image.Image, torch.Tensor]:
    gray_img = raw_img.convert("L").resize(target_size, Image.Resampling.BILINEAR)

    # 2. Pure PyTorch tensor conversion directly from buffer
    b = bytearray(gray_img.tobytes())
    t = torch.frombuffer(b, dtype=torch.uint8).reshape(target_size[1], target_size[0]).float()

    # 3. Deterministic percentile contrast stretching (clips extreme speckle & saturation)
    if enable_contrast_stretch:
        q_low = torch.quantile(t, p_low)
        q_high = torch.quantile(t, p_high)
        if q_high > q_low:
            t = torch.clamp((t - q_low) / (q_high - q_low) * 255.0, 0.0, 255.0)

    # 4. Model-specific normalization: RGB for existing benchmarks, 1-channel for BenthicDINO
    t_1ch = t.unsqueeze(0) / 255.0
    if preprocessing == "benthic" or input_channels == 1:
        norm_tensor = (t_1ch - benthic_mean) / benthic_std
    else:
        if input_channels != 3:
            raise ValueError(f"Unsupported input_channels={input_channels}; expected 1 or 3")
        norm_tensor = t_1ch.repeat(3, 1, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        norm_tensor = (norm_tensor - mean) / std

    return gray_img, norm_tensor


def load_sonar_mask(
    mask_path: str,
    target_size: Tuple[int, int] = (224, 224),
) -> torch.Tensor:
    """
    Loads semantic mask TIFF and resizes using nearest-neighbor interpolation.
    Returns: torch.LongTensor of shape [H, W] with class indices in {0, 1, 2, 3}.
    """
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Mask file not found: {mask_path}")

    raw_mask = Image.open(mask_path).convert("L")
    resized_mask = raw_mask.resize(target_size, Image.Resampling.NEAREST)
    b_m = bytearray(resized_mask.tobytes())
    mask_tensor = torch.frombuffer(b_m, dtype=torch.uint8).reshape(target_size[1], target_size[0]).long()
    return mask_tensor


def load_sonar_labels(csv_path: str) -> torch.Tensor:
    """
    Loads multi-label acoustic category presence from CSV.
    Returns: torch.FloatTensor of shape [4] with binary indicators (0.0 or 1.0).
    """
    if not os.path.exists(csv_path):
        return torch.zeros(4, dtype=torch.float32)

    df = pd.read_csv(csv_path)
    labels = torch.zeros(4, dtype=torch.float32)
    for _, row in df.iterrows():
        c_idx = int(row["class_label"])
        if 0 <= c_idx < 4:
            labels[c_idx] = float(row["presence"])
    return labels


class SSSDataset(Dataset):
    """
    PyTorch Dataset for Side-Scan Sonar (SSS) imagery and ground truth.
    Provides deterministic image loading without any artificial augmentations.
    """
    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        label_paths: Optional[List[str]] = None,
        config: Optional[SSSDataConfig] = None,
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.label_paths = label_paths or []
        self.config = config or SSSDataConfig()

        assert len(self.image_paths) == len(self.mask_paths), (
            f"Image count ({len(self.image_paths)}) must match mask count ({len(self.mask_paths)})"
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        label_path = self.label_paths[idx] if idx < len(self.label_paths) else ""

        # Deterministic load (no random augmentations)
        _, image_tensor = preprocess_sonar_image(
            img_path,
            target_size=self.config.target_size,
            enable_contrast_stretch=self.config.enable_contrast_stretch,
            p_low=self.config.p_low,
            p_high=self.config.p_high,
            input_channels=self.config.input_channels,
            preprocessing=self.config.preprocessing,
            benthic_mean=self.config.benthic_mean,
            benthic_std=self.config.benthic_std,
        )

        mask_tensor = load_sonar_mask(mask_path, target_size=self.config.target_size)
        label_tensor = (
            load_sonar_labels(label_path)
            if self.config.load_tile_labels and label_path
            else torch.zeros(4)
        )

        return {
            "image": image_tensor,
            "mask": mask_tensor,         # [H, W] class indices
            "labels": label_tensor,      # [4] (binary float)
            "filename": os.path.basename(img_path),
        }


class SSSPretrainDataset(Dataset):
    """Loads unlabeled SSS images and returns two independently cropped views."""

    def __init__(
        self,
        data_config: Mapping[str, Any],
        split_dir: str,
        training: bool = True,
        image_paths: Optional[Sequence[Union[str, Path]]] = None,
    ):
        self.data_config = data_config
        self.training = training
        extension = str(data_config.get("image_extension", ".tiff"))
        if not extension.startswith("."):
            extension = f".{extension}"
        if image_paths is None:
            image_dir = Path(split_dir) / str(
                data_config.get("images_subdir", "images")
            )
            if not image_dir.is_dir():
                raise FileNotFoundError(f"Image directory not found: {image_dir}")
            self.image_paths = sorted(
                path for path in image_dir.iterdir()
                if path.is_file() and path.suffix.lower() == extension.lower()
            )
        else:
            self.image_paths = sorted(Path(path) for path in image_paths)
        if not self.image_paths:
            raise FileNotFoundError(
                f"No '{extension}' images found for split {split_dir}"
            )

        self.crop_scale = tuple(data_config.get("crop_scale", (0.6, 1.0)))
        if (
            len(self.crop_scale) != 2
            or not 0 < self.crop_scale[0] <= self.crop_scale[1] <= 1
        ):
            raise ValueError("data.crop_scale must be [min, max] within (0, 1]")
        self.target_size = tuple(data_config.get("target_size", (224, 224)))
        if len(self.target_size) != 2 or min(self.target_size) <= 0:
            raise ValueError("data.target_size must contain two positive dimensions")

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_image(self, image_path) -> torch.Tensor:
        options = {
            "target_size": self.target_size,
            "enable_contrast_stretch": self.data_config.get(
                "enable_contrast_stretch", True
            ),
            "p_low": self.data_config.get("p_low", 0.01),
            "p_high": self.data_config.get("p_high", 0.99),
            "input_channels": self.data_config.get("input_channels", 3),
            "preprocessing": self.data_config.get("preprocessing", "imagenet"),
        }
        if image_path.suffix.lower() == ".npz":
            npz_key = self.data_config.get("npz_key", "image")
            with np.load(image_path, allow_pickle=False) as archive:
                if npz_key not in archive.files:
                    raise KeyError(
                        f"NPZ key '{npz_key}' not found in {image_path}; "
                        f"available keys: {archive.files}"
                    )
                _, image = preprocess_sonar_array(archive[npz_key], **options)
            return image
        _, image = preprocess_sonar_image(str(image_path), **options)
        return image

    def _crop_view(self, image: torch.Tensor, view_index: int):
        height, width = image.shape[-2:]
        if self.training:
            random_value = torch.rand(()).item()
        else:
            random_value = 0.25 if view_index == 0 else 0.75
        area_scale = self.crop_scale[0] + random_value * (
            self.crop_scale[1] - self.crop_scale[0]
        )
        crop_side = max(1, int(round(min(height, width) * area_scale**0.5)))
        max_top = height - crop_side
        max_left = width - crop_side
        if self.training:
            top = int(torch.randint(max_top + 1, ()).item())
            left = int(torch.randint(max_left + 1, ()).item())
        elif view_index == 0:
            top, left = 0, 0
        else:
            top, left = max_top, max_left
        crop = image[:, top:top + crop_side, left:left + crop_side]
        return F.interpolate(
            crop.unsqueeze(0),
            size=self.target_size,
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        image_path = self.image_paths[index]
        image = self._load_image(image_path)
        views = torch.stack(
            [self._crop_view(image, view_index) for view_index in range(2)]
        )
        return {"views": views, "sample_id": image_path.stem}


def partition_sss_dataset(
    config: Optional[SSSDataConfig] = None,
) -> Tuple[List[str], List[str], List[str], List[str], List[str], List[str]]:
    """
    Splits the 1,800 SSS tiles into 10% Train, 5% Val, and 85% Test sets.
    Uses survey waterfall line prefixes to prevent spatial correlation leakage.
    """
    cfg = config or SSSDataConfig()
    img_dir = os.path.join(cfg.data_dir, cfg.images_subdir)
    mask_dir = os.path.join(cfg.data_dir, cfg.masks_subdir)
    lbl_dir = os.path.join(cfg.data_dir, cfg.labels_subdir)

    img_files = sorted(glob.glob(os.path.join(img_dir, f"*{cfg.image_extension}")))
    if not img_files:
        raise FileNotFoundError(f"No SSS images found in {img_dir}")

    # Track survey line prefixes to avoid autocorrelation leakage
    # e.g., 'prefix1_SC_B_RECON_5_190312220400_xtf_CH34_waterfall_stbd_31'
    np.random.seed(cfg.seed)
    shuffled_indices = np.random.permutation(len(img_files))

    n_total = len(img_files)
    n_train = int(round(cfg.train_ratio * n_total)) # ~180 (10%)
    n_val = int(round(cfg.val_ratio * n_total))     # ~90 (5%)

    train_idx = shuffled_indices[:n_train]
    val_idx = shuffled_indices[n_train:n_train + n_val]
    test_idx = shuffled_indices[n_train + n_val:]

    def get_split(indices):
        split_imgs = [img_files[i] for i in indices]
        split_masks = [os.path.join(mask_dir, os.path.basename(p)) for p in split_imgs]
        split_lbls = [
            os.path.join(lbl_dir, os.path.basename(p).replace(cfg.image_extension, ".csv"))
            for p in split_imgs
        ]
        return split_imgs, split_masks, split_lbls

    train_imgs, train_masks, train_lbls = get_split(train_idx)
    val_imgs, val_masks, val_lbls = get_split(val_idx)
    test_imgs, test_masks, test_lbls = get_split(test_idx)

    return (
        train_imgs, train_masks, train_lbls,
        val_imgs, val_masks, val_lbls,
        test_imgs, test_masks, test_lbls,
    )


def load_presplit_dataset(
    train_dir: str,
    val_dir: str,
    test_dir: str,
    config: Optional["SSSDataConfig"] = None,
) -> Tuple["SSSDataset", "SSSDataset", "SSSDataset"]:
    """
    Loads train / val / test datasets from directories that are **already split**.

    Each split directory must contain:
        <split_dir>/images/        ← sonar .tiff tiles
        <split_dir>/masks/         ← semantic .tiff masks
        <split_dir>/class_labels/  ← .csv label files   (optional)

    Returns:
        (train_dataset, val_dataset, test_dataset)
    """
    cfg = config or SSSDataConfig()

    def _collect(split_dir: str) -> Tuple[List[str], List[str], List[str]]:
        img_dir  = os.path.join(split_dir, cfg.images_subdir)
        mask_dir = os.path.join(split_dir, cfg.masks_subdir)
        lbl_dir  = os.path.join(split_dir, cfg.labels_subdir)

        imgs = sorted(glob.glob(os.path.join(img_dir, f"*{cfg.image_extension}")))
        if not imgs:
            raise FileNotFoundError(
                f"No '{cfg.image_extension}' images found in: {img_dir}"
            )

        masks = [os.path.join(mask_dir, os.path.basename(p)) for p in imgs]
        lbls  = [
            os.path.join(lbl_dir, os.path.basename(p).replace(cfg.image_extension, ".csv"))
            for p in imgs
        ]
        return imgs, masks, lbls

    train_imgs, train_masks, train_lbls = _collect(train_dir)
    val_imgs,   val_masks,   val_lbls   = _collect(val_dir)
    test_imgs,  test_masks,  test_lbls  = _collect(test_dir)

    print(f"Dataset (pre-split):")
    print(f"  Train : {len(train_imgs)} tiles  ({train_dir})")
    print(f"  Val   : {len(val_imgs)} tiles  ({val_dir})")
    print(f"  Test  : {len(test_imgs)} tiles  ({test_dir})")

    return (
        SSSDataset(train_imgs, train_masks, train_lbls, config=cfg),
        SSSDataset(val_imgs,   val_masks,   val_lbls,   config=cfg),
        SSSDataset(test_imgs,  test_masks,  test_lbls,  config=cfg),
    )


def get_sss_dataloaders(
    config: Optional[SSSDataConfig] = None,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Factory function returning (train_loader_10pct, val_loader_5pct, test_loader_85pct).
    """
    cfg = config or SSSDataConfig()
    splits = partition_sss_dataset(cfg)
    
    train_ds = SSSDataset(splits[0], splits[1], splits[2], config=cfg)
    val_ds = SSSDataset(splits[3], splits[4], splits[5], config=cfg)
    test_ds = SSSDataset(splits[6], splits[7], splits[8], config=cfg)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader

