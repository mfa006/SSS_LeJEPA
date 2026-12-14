# SSS-LeJEPA: Side-Scan Sonar Linear Probing with LeJEPA Backbones

Evaluation suite for benchmarking frozen vision backbone representations on
**Side-Scan Sonar (SSS) semantic segmentation** using dense linear probing.
Built on top of [LeJEPA](https://arxiv.org/abs/2511.08544) pre-trained models
and standard baselines (ResNet-34, ConvNeXt-Tiny).

> [!NOTE]
> The linear probe is a **single 1×1 convolution** — zero hidden layers, zero
> fine-tuning — trained on only **10% of the dataset (~180 tiles)**. This
> measures the intrinsic quality of the frozen representations.

---

## Project Structure

```
SSS_LeJEPA/
├── sss_probe/              # Core Python package
│   ├── config.py           # Data configs, backbone specs, probe hyperparams
│   ├── dataset.py          # SSS dataset loader & few-shot partitioner
│   ├── backbones.py        # Frozen feature extractors (LeJEPA / ResNet / ConvNeXt)
│   ├── probe.py            # DenseLinearProbe & GlobalLinearProbe
│   ├── trainer.py          # Training, checkpointing, evaluation engine
│   └── metrics.py          # mIoU, mDice, PCA maps, class separation
├── scripts/
│   ├── run_dense_linear_probe.py    # Main training + eval script
│   └── run_feature_separation.py   # Unsupervised PCA / separation benchmark
├── tests/
│   └── test_sss_probe_blueprint.py # Unit tests
├── eval/
│   ├── cache/              # Pre-extracted feature tensors (.pt)
│   ├── checkpoints/        # Trained probe weights (.pt)
│   └── results/            # Metrics JSON/CSV + plots
└── test/                   # SSS dataset (1,800 tiles)
    ├── images/             # .tiff sonar waterfall images
    ├── masks/              # .tiff semantic masks (classes 0–3)
    └── class_labels/       # .csv per-tile label presence
```

---

## Acoustic Semantic Classes

| ID | Class |
|----|-------|
| 0 | Ripples |
| 1 | Maerl |
| 2 | Rocks |
| 3 | Mud |

---

## Supported Backbones

| `<model_name>` | Family | Feature Dim | Grid | Params |
|---|---|---|---|---|
| `lejepa_vits16` | ViT-S/16 (LeJEPA) | 384 | 14×14 | 21.7 M |
| `lejepa_vitb16` | ViT-B/16 (LeJEPA) | 768 | 14×14 | 86.6 M |
| `resnet34` | ResNet-34 | 512 | 7×7 | 21.3 M |
| `convnext_tiny` | ConvNeXt-Tiny | 768 | 7×7 | 27.8 M |

---

## Installation

```bash
cd /path/to/SSS_LeJEPA
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
pip install timm transformers huggingface_hub tqdm matplotlib scikit-learn pillow pandas
```

---

## Verify Installation

```bash
pytest tests/test_sss_probe_blueprint.py -v
```

---

## Feature Separation (Unsupervised, Zero Training)

Visualise PCA feature maps and measure class separation without any probe training:

```bash
python scripts/run_feature_separation.py \
    --image   test/images/<your_tile>.tiff \
    --mask    test/masks/<your_tile>.tiff \
    --models  <model_name> \
    --device  <cuda|cpu> \
    --output  eval/results/feature_separation_comparison.png
```

Compare multiple backbones in one run:

```bash
python scripts/run_feature_separation.py \
    --image   test/images/<your_tile>.tiff \
    --mask    test/masks/<your_tile>.tiff \
    --models  lejepa_vits16 resnet34 convnext_tiny \
    --device  cuda \
    --output  eval/results/feature_separation_comparison.png
```

Compare an SSS-pretrained checkpoint with its raw pretrained backbone:

```bash
python scripts/run_feature_separation.py \
    --image   test/images/<your_tile>.tiff \
    --mask    test/masks/<your_tile>.tiff \
    --models  convnext_tiny \
    --sss-checkpoint /path/to/checkpoints/<checkpoint>_best.pt \
    --device  cuda \
    --output  eval/results/convnext_sss_feature_separation.png
```

`--sss-checkpoint` also accepts `*_latest.pt` and `*_encoder.pt`. The script
loads the encoder weights strictly, displays an additional SSS-pretrained
feature map, and uses the checkpoint's saved preprocessing settings for both
the SSS and raw-backbone comparison.

---

## Dense Linear Probe Training & Evaluation

All settings — data paths, backbone, and hyperparameters — are read from a single YAML file.
Edit [`configs/linear_probe.yaml`](configs/linear_probe.yaml) before running.

```bash
python scripts/run_dense_linear_probe.py --config configs/linear_probe.yaml
```

To use a custom config file:

```bash
python scripts/run_dense_linear_probe.py --config <path/to/your_config.yaml>
```

**Key fields in the YAML:**

| Section | Key | Default | Description |
|---|---|---|---|
| `data` | `train_dir` | — | Root of the **training** split (must contain `images/`, `masks/`, `class_labels/`) |
| `data` | `val_dir` | — | Root of the **validation** split |
| `data` | `test_dir` | — | Root of the **test** split |
| `model` | `name` | `lejepa_vits16` | Frozen backbone — see Supported Backbones table |
| `model` | `device` | `cuda` | `cuda` or `cpu` |
| `probe` | `norm_type` | `batchnorm` | `batchnorm` \| `layernorm` \| `l2` \| `none` |
| `training` | `epochs` | `30` | Training epochs |
| `training` | `learning_rate` | `0.001` | AdamW learning rate |
| `training` | `batch_size` | `32` | Batch size |
| `training` | `early_stopping_patience` | `10` | Epochs without val mIoU improvement before stopping |
| `output` | `cache_dir` | `eval/cache` | Pre-extracted feature tensors |
| `output` | `checkpoint_dir` | `eval/checkpoints` | Trained probe `.pt` |
| `output` | `results_dir` | `eval/results` | Metrics JSON/CSV + plots |

> [!TIP]
> Non-Benthic features are cached automatically on first run. BenthicDINO
> extracts every fused-grid training feature into temporary disk-backed scratch
> storage for the original scikit-learn fit, then removes that temporary data.
> Set `benthic_dino.scratch_dir` (or `output.cache_dir`) to a filesystem with
> enough free space before running the BenthicDINO probe.


For BenthicDINO, `pixel_accuracy` and mIoU are computed over fused feature-grid
cells, not source-image pixels: the mask is sampled at grid-cell centers and the
classifier predicts each grid cell. The PNG visualization bilinearly resizes
the classifier's decision scores before `argmax`, matching the other backbones'
display behavior; this does not change grid-level metrics.

---


## Data Layout

Data must be pre-split into three directories. Each must follow the same structure:

```
<split_dir>/
├── images/        ← sonar .tiff tiles
├── masks/         ← semantic .tiff masks
└── class_labels/  ← .csv per-tile label presence  (optional)
```

Set `data.train_dir`, `data.val_dir`, and `data.test_dir` in `configs/linear_probe.yaml` accordingly.

---

## SSS LeJEPA Pretraining

The unlabeled pretraining pipeline scans one unified dataset directory and
creates a deterministic train/validation split at startup. It expects matching
NPZ and PNG filename stems, uses the NPZ array for training, and creates two
independent crops per image. Set `data.root`, `data.npz_key`, and the configured
split fractions/seed to match your data. For the configured SSS dataset, the
NPZ key is `data` and its values are `float32` in `[0, 1]`; conversion to 8-bit
uses the same floor scaling as the paired PNG previews. The PNG files are also
logged as validation previews to W&B. The root must be a filesystem path
available to the training process, not an `sftp://` URL.

Pretraining supports LeJEPA ViT, ResNet-34, and ConvNeXt-Tiny backbones with
the same two-view invariance and SIGReg objective. ViT models load their
LeJEPA-pretrained Hugging Face weights; `model.pretrained` controls whether
timm-backed ResNet/ConvNeXt models start from their pretrained weights (default
`true`).

Edit `data.root` and the split settings in
[`configs/pretrain_lejepa.yaml`](configs/pretrain_lejepa.yaml), then launch the
two configured MIG devices with DDP:

```bash
conda run -n lejepa bash scripts/run_pretrain_lejepa_ddp.sh
```

For one GPU, use the single-GPU option (defaults to the first configured MIG
UUID), or choose a specific GPU/MIG UUID:

```bash
conda run -n lejepa bash scripts/run_pretrain_lejepa_ddp.sh --single-gpu
conda run -n lejepa bash scripts/run_pretrain_lejepa_ddp.sh --gpu MIG-...
```

The launcher sets `training.world_size` in the loaded run configuration to
match the selected mode; the saved run config records the effective value.
The YAML itself is not modified.

The launcher starts one process per MIG UUID. This is required because the
installed CUDA runtime enumerates only one MIG instance per process; each
process uses its isolated device as `cuda:0` while both join the same DDP
process group. Set `MASTER_PORT` if the default port is already in use.

W&B is enabled by default. The DDP launcher loads the repository-root `.env`
and exports `WANDB_API_KEY`; it also maps a legacy lowercase `wandb_api_key`
entry to the uppercase name expected by W&B. Alternatively, provide
`WANDB_API_KEY` through the environment. Do not put credentials in the YAML.
Set `wandb.mode` to `offline` to queue a run locally. The trainer logs
training and unlabeled-validation losses. Checkpoints are grouped by model
under `checkpoint.output_dir/<model_name>/`; `checkpoint.customized_name`
sets the name included with the model, readable hyperparameters, and a
configuration fingerprint. Each run folder contains matching
`*_best.pt` and `*_latest.pt` files, periodic resumable checkpoints,
`*_encoder.pt` for downstream initialization, and `pretrain.yaml`. Set
`checkpoint.resume` to a saved `*_latest.pt` to continue a run with the
original training configuration. For manual launches, `training.world_size`
must match the number of processes; `data.batch_size` is per GPU, and
checkpoint names include both the per-GPU and effective global batch sizes.

Early stopping monitors `validation/total_loss`. Configure it under
`training.early_stopping` with `enabled`, `patience`, `min_delta`, and
`min_epochs`. Training stops only after `min_epochs` and after `patience`
consecutive completed epochs without an improvement greater than `min_delta`.
The stop decision is synchronized across distributed workers; the best and
latest checkpoints are still saved.

Pretraining is configured with `device: cuda` and will fail rather than fall
back to CPU if CUDA is unavailable or the installed PyTorch build does not
support the GPU architecture. Install a compatible CUDA-enabled PyTorch build
before running on the target GPU.


---

## Data Layout

Data must be pre-split into three directories. Each must follow the same structure:

```
<split_dir>/
├── images/        ← sonar .tiff tiles
├── masks/         ← semantic .tiff masks
└── class_labels/  ← .csv per-tile label presence  (optional)
```

Set `data.train_dir`, `data.val_dir`, and `data.test_dir` in `configs/linear_probe.yaml` accordingly.

---
 