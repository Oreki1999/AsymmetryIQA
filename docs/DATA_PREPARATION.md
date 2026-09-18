# DIV2K preparation

**Required before training: `sub_crop → LMDB → check`.** [Back to README](../README.md) · [Training](TRAINING.md)

## 1. Arrange the original images

Obtain the DIV2K HR images and their official bicubic ×4 LR pairs from the [DIV2K dataset page](https://data.vision.ee.ethz.ch/cvl/DIV2K/). Extract them as follows:

```text
datasets/DIV2K/
├── DIV2K_train_HR/                 # 0001.png … 0800.png
├── DIV2K_train_LR_bicubic/X4/     # 0001x4.png … 0800x4.png
├── DIV2K_valid_HR/                 # 0801.png … 0900.png
└── DIV2K_valid_LR_bicubic/X4/     # 0801x4.png … 0900x4.png
```

Training uses the 800 training pairs. Validation uses the 100 validation pairs without offline sub-cropping. The SR validation filename template is `{}x4`; AE reads the same HR folder for input and target.

## 2. Extract aligned subimages (sub_crop)

```bash
python scripts/data_preparation/prepare_div2k.py crop --workers 8
```

The defaults are HR crop 512 and stride 256, with LR crop 128 and stride 64. Both images use the same LR-grid coordinates. The script removes an optional `x4` filename suffix and writes matching keys, such as `0001_s00001.png`, in both output directories. It validates pairing, image decoding, RGB channels and ×4 geometry. A bottom/right HR remainder of at most three pixels is mod-cropped to the LR size.

```text
datasets/DIV2K/DIV2K_train_HR_sub/
datasets/DIV2K/DIV2K_train_LR_bicubic_X4_sub/
```

Offline storage crops are larger than the **256×256 / 64×64 random training patches**. Every YAML uses `gt_size: 256`; flips and rotations are applied to each pair together. AE uses identical 256×256 HR crops for input and target.

Custom source paths:

```bash
python scripts/data_preparation/prepare_div2k.py crop --hr /data/DIV2K_train_HR --lr /data/DIV2K_train_LR_bicubic/X4 --output datasets/DIV2K --crop-size 512 --step 256 --workers 8
```

## 3. Build LMDB and metadata

```bash
python scripts/data_preparation/prepare_div2k.py lmdb
```

This writes the two databases and each database's `meta_info.txt`:

```text
datasets/DIV2K/DIV2K_train_HR_sub.lmdb/
datasets/DIV2K/DIV2K_train_LR_bicubic_X4_sub.lmdb/
```

All four architectures and both stages use these paths. AE uses only the HR database. It does not use bicubic LR images.

Use `--map-size-gb 64` if an unusually large dataset needs a higher LMDB limit; this limit applies separately to each database. Source images are retained. Existing output folders/databases are rejected to prevent mixing different preprocessing runs. After an interrupted build, inspect and remove only the incomplete output directories before rerunning.

## 4. Verify the databases

```bash
python scripts/data_preparation/prepare_div2k.py check
```

The checker decodes every stored pair, verifies ×4 dimensions, and compares image keys with both metadata files. Training should start only after this command succeeds.

For external storage, change the dataset roots in the selected YAML or create a directory link under `datasets/DIV2K`. Paths are relative to the project root. Keep validation images separate from training subimages.
