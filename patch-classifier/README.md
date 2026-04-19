# Patch Classifier

Training framework for the multimodal annual degradation task in `task.md`.

## Environment

Use the provided conda environment:

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/python -m patch_classifier.train --config configs/resnet18_bilstm.yaml
```

The framework uses `torch`, `torchvision`, `rasterio`, `numpy`, `PyYAML`, `tqdm`, and `scikit-learn`.
If `scikit-learn` is missing, install it yourself in the target environment:

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/bin/conda install -p /dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai -c conda-forge scikit-learn -y
```

## Smoke Check

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/python scripts/smoke_check.py --config configs/resnet18_bilstm.yaml --year 2025 --samples 2
```

## Train

By default, positive samples are oversampled four times per epoch
(`data.positive_oversample_factor: 4.0`). The same number of negative samples
is randomly selected each epoch. Spatial augmentation is applied only to
positive samples, using flips and 90-degree rotations. Negative samples are not
augmented.

The default config keeps a few labeled train tiles for validation. To train on
all train tiles after choosing hyperparameters, set `data.val_tiles: []` or
`data.val_fraction: 0`.
`best.pt` uses validation IoU by default (`train.monitor: "iou"`). Early
stopping is enabled by default (`train.patience: 10`).
Training outputs are written under `output/` in a timestamped run directory,
for example `output/resnet18_bilstm_20260418_153000`.

All three branches use ImageNet-pretrained ResNet18 weights. The S1 and AEF
first convolution layers are replaced and randomly initialized. The S2 first
convolution is expanded to 12 channels: B4/B3/B2 reuse the pretrained RGB
weights, and the remaining S2 channels are randomly initialized.

The default config is `ResNet18 + BiLSTM`:

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/torchrun --standalone --nproc_per_node=4 -m patch_classifier.train \
  --config configs/resnet18_bilstm.yaml
```

`configs/swin_light_transformer.yaml` uses a lightweight Swin + temporal
Transformer. Inputs are padded to `32x32`, then passed through a custom Swin
backbone with `patch_size=2`, `embed_dim=64`, `window_size=4`,
`depths=[2,2,2,2]`, and `num_heads=[2,4,8,16]`. It reuses as much of the
torchvision Swin-T pretrained state as shape-compatible layers allow. For S2,
B4/B3/B2 reuse pretrained RGB filters in the first patch embedding and the
remaining S2 channels are randomly initialized.

`configs/swin_light_bilstm.yaml` uses the same lightweight Swin backbone, but
replaces the temporal Transformer with a BiLSTM over monthly features.

## Preprocess Cache

For faster training, materialize aligned patches once:

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/python -m patch_classifier.preprocess \
  --config configs/resnet18_bilstm.yaml \
  --output-dir cache/patches/default \
  --batch-size 32 \
  --num-workers 16 \
  --overwrite
```

The cache stores unaugmented S1/S2/AEF patches as mmap-backed `.npy` arrays.
Positive oversampling, negative resampling, and positive-only spatial
augmentation still happen during training.

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/python -m patch_classifier.train --config configs/resnet18_bilstm.yaml
```

For 4 GPUs, launch the same trainer with `torchrun`:

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/torchrun --standalone --nproc_per_node=4 -m patch_classifier.train \
  --config configs/swin_light_transformer.yaml \
  --use-cache \
  --cache-dir cache/patches/default
```

`train.batch_size` is per GPU, so the effective global batch size is
`train.batch_size * nproc_per_node`.

Useful quick-run overrides:

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/python -m patch_classifier.train \
  --config configs/resnet18_bilstm.yaml \
  --max-tiles 2 \
  --max-train-samples 64 \
  --max-val-samples 32 \
  --epochs 1
```

## Inference

```bash
/dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/di97fer/miniconda3/envs/tumai/bin/python -m patch_classifier.infer \
  --config configs/resnet18_bilstm.yaml \
  --checkpoint output/<run_name>/best.pt \
  --year 2025 \
  --stride 8 \
  --write-binary
```

Set `--stride 1` for dense center-pixel maps.
