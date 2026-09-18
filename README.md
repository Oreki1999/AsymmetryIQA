# AsymmetryIQA

Implementation of **Assessment-Optimization Asymmetry in Perceptual Image Restoration**.

Jiabei Zhang, Siyu Wu, Qi Wang, Zongliang Huo

[中文](README_CN.md) · [Experiments](docs/EXPERIMENTS.md) · [Training](docs/TRAINING.md) · [IQA weights](docs/IQA_WEIGHTS.md)

The experiments compare DISTS-style perceptual objectives across SwinIR, HAT, SRResNet and SD3 AutoencoderKL, together with a study of discriminator architectures and adversarial loss weights. Training is based on BasicSR.

## Data preparation

**Prepare DIV2K before training: sub_crop → LMDB → check.** See [dataset preparation](docs/DATA_PREPARATION.md) for the expected directory structure.

```bash
python scripts/data_preparation/prepare_div2k.py crop --workers 8
python scripts/data_preparation/prepare_div2k.py lmdb
python scripts/data_preparation/prepare_div2k.py check
```

Subimages are stored at 512×512 HR / 128×128 LR. Training uses aligned 256×256 HR / 64×64 LR crops. The autoencoder uses HR crops as both input and target.

## Installation

Python 3.10–3.12, PyTorch 2.6 and torchvision 0.21 are required. Install a PyTorch build compatible with your CUDA environment, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -e .
```

Run the commands below from the project root. The package uses the `basicsr` namespace; a separate environment is recommended. Training uses Linux and NVIDIA GPUs.

## Experiments

| Model | Task | Perceptual backbones | Objectives |
| --- | --- | --- | --- |
| SwinIR | ×4 SR | 6 | Per.; Rec.+Per.; Per.+Adv.; Rec.+Per.+Adv. |
| HAT | ×4 SR | 6 | Same four objectives |
| SRResNet | ×4 SR | 6 | Same four objectives |
| SD3 AutoencoderKL | Reconstruction | 6 | Rec.+Per.; Rec.+Per.+Adv. |

The [experiment index](docs/EXPERIMENTS.md) lists the YAML files and their corresponding tables and figures. It includes L1 initialization, the main objective comparisons, scalar/patch discriminators and the adversarial-weight sweep.

Five IQA parameter files are included in [`weights/iqa/`](weights/iqa/README.md). They contain the alpha/beta weights for VGG, ResNet-50, ConvNeXt, CLIP-ViT and Swin; pretrained feature backbones are downloaded separately. The VGG-16-R parameters are not yet included, so its configurations are not ready to run. IQA training and benchmark evaluation code will be added separately.

## Training

Train with L1 for 100K iterations, then initialize the selected 400K-iteration experiment from that checkpoint. Both stages use Adam, initial learning rate 2e-4 and total batch size 32. Second-stage loss weights are 0.01 for reconstruction, 1 for perception and 0.005 for adversarial training, except in the weight sweep.

```bash
# L1 initialization
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/swinir/train_swinir_x4_l1.yml --launcher pytorch

# Reconstruction + perception + adversarial training
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg.yml --launcher pytorch
```

The second stage loads `experiments/train_swinir_x4_l1/models/net_g_100000.pth`. See [training and inference](docs/TRAINING.md) for the other architectures, GPU settings and resuming. Implementation details are listed in the [training notes](docs/TRAINING.md#implementation-notes).

## Tests

```bash
python scripts/generate_experiment_catalog.py --check
python -m unittest discover -s tests/test_scripts -v
python -m unittest discover -s tests/test_release -v
```

These tests run on CPU. The SD3 forward/backward test requires several GB of RAM.

## Citation

```bibtex
@unpublished{zhang2026asymmetry,
  title={Assessment-Optimization Asymmetry in Perceptual Image Restoration},
  author={Zhang, Jiabei and Wu, Siyu and Wang, Qi and Huo, Zongliang},
  year={2026},
  note={Manuscript}
}
```

## Acknowledgements

This project builds on [BasicSR](https://github.com/XPixelGroup/BasicSR), [SwinIR](https://github.com/JingyunLiang/SwinIR), [HAT](https://github.com/XPixelGroup/HAT), [DISTS](https://github.com/dingkeyan93/DISTS), [CLIP](https://github.com/openai/CLIP), [timm](https://github.com/huggingface/pytorch-image-models) and [Diffusers](https://github.com/huggingface/diffusers). The AE follows the [SD3 reference architecture](https://github.com/Stability-AI/sd3-ref).

Project code is licensed under [MIT](LICENSE). BasicSR code is covered by [Apache 2.0](LICENSE.txt); additional notices are in [licenses/](licenses/README.md).
