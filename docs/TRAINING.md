# Training and inference

**First run [sub_crop → LMDB → check](DATA_PREPARATION.md).** [Experiment catalog](EXPERIMENTS.md) · [IQA weights](IQA_WEIGHTS.md)

## Training settings

| Setting | L1 initialization | Second stage |
| --- | --- | --- |
| Iterations | 100,000 | 400,000 |
| Initial G / D learning rate | 2e-4 / — | 2e-4 / 2e-4 when applicable |
| Optimizer | Adam | Adam |
| Total batch | 32 | 32 |
| LR milestones | Constant | 150K, 300K, 350K, 375K; factor 0.5 |
| L1 coefficient | 1 | 0.01, when included |
| Perceptual coefficient | — | 1 |
| Adversarial coefficient | — | 0.005; overridden only in the Figure 10 sweep |
| HR patch | 256×256 | 256×256 |

The three SR networks use ×4 bicubic pairs, with 64×64 LR input. SD3 AE takes a 256×256 HR image and reconstructs that same image. All second-stage runs initialize the generator from their own architecture's 100K L1 checkpoint. Discriminators start randomly and alternate one update with each generator update.

All adversarial configurations use `RelativisticGANModel`, implementing the manuscript's relativistic-average objective. YAML `gan_type: vanilla` selects BCE-with-logits; it does not select the non-relativistic training algorithm. Means are computed across the minibatch, retaining spatial positions for patch heads.

## 1. Run initialization

Execute from the project root after installation:

```bash
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/swinir/train_swinir_x4_l1.yml --launcher pytorch
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/hat/train_hat_x4_l1.yml --launcher pytorch
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/srresnet/train_srresnet_x4_l1.yml --launcher pytorch
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/ae/train_ae_x1_l1.yml --launcher pytorch
```

Run only the architectures needed for your experiment. Each job saves to its own `experiments/<configuration name>/` directory. The second stage explicitly loads `models/net_g_100000.pth`, not `net_g_latest.pth`. The AE initialization is a prerequisite, not an additional result reported in Table A.3.

## 2. Select a second-stage experiment

Copy a YAML path from the [catalog](EXPERIMENTS.md). Examples:

```bash
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg.yml --launcher pytorch
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/hat/train_hat_x4_perceptual_resnet50.yml --launcher pytorch
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/srresnet/train_srresnet_x4_perceptual_gan_clip_vit.yml --launcher pytorch
python -m torch.distributed.run --nproc_per_node=4 basicsr/train.py -opt custom_options/ae/train_ae_x1_l1_perceptual_vgg.yml --launcher pytorch
```

The Bash wrapper is equivalent: `bash scripts/dist_train.sh 4 CONFIG.yml`.

Stage two uses the IQA parameter file specified by the selected configuration. Pretrained VGG, ResNet, ConvNeXt, Swin and CLIP feature weights may download on first construction. A frozen random VGG uses the seed supplied with its IQA parameters.

## GPU count and resuming

The default is four processes with batch 8 per GPU. When changing GPU count, preserve `world_size × batch_size_per_gpu = 32`. For one GPU:

```bash
python basicsr/train.py -opt custom_options/swinir/train_swinir_x4_l1.yml --force_yml num_gpu=1 datasets:train:batch_size_per_gpu=32
```

This requires sufficient VRAM; reducing the total batch changes the paper protocol. Gradient accumulation is not implemented. The SD3 adapter enables gradient checkpointing in every AE YAML to reduce activation memory.

To resume an interrupted run, use the same YAML and add `--auto_resume` to the original launch command. Initialization from `pretrain_network_g` starts a new stage; resuming restores optimizer/scheduler state as well. Saved models, training states and logs are under `experiments/<name>/`; TensorBoard logs are under `tb_logger/<name>/`.

## Inference

One entry point reads the exact generator architecture from its training YAML. It loads the `params` checkpoint, pads to the generator's required spatial multiple, and crops the result to the original extent.

```bash
python inference/restore.py -opt custom_options/swinir/train_swinir_x4_l1_perceptual_vgg.yml --checkpoint experiments/train_swinir_x4_l1_perceptual_vgg/models/net_g_400000.pth --input datasets/DIV2K/DIV2K_valid_LR_bicubic/X4 --output results/swinir_vgg

python inference/restore.py -opt custom_options/ae/train_ae_x1_l1_perceptual_vgg.yml --checkpoint experiments/train_ae_x1_l1_perceptual_vgg/models/net_g_400000.pth --input datasets/DIV2K/DIV2K_valid_HR --output results/ae_vgg
```

Use LR input for SR and HR input for AE. Inference does not construct the IQA losses or require IQA parameters. Outputs are PNGs; existing output files are rejected. Full DIV2K images may require substantial VRAM, especially with the AE attention layers.

## Implementation notes

The configurations use the following implementation settings; these details are not all specified in the manuscript:

- Stage-one generators start randomly, with a constant learning rate.
- AE uses the same 100K + 400K schedule. Diffusers `AutoencoderKL` is initialized from the SD3 architecture; pretrained SD3 weights are not required.
- The AE uses 16 latent channels, channel widths 128/256/512/512, two residual layers per encoder block, mid-block attention, and no quant/post-quant convolution, matching the [SD3 reference architecture](https://github.com/Stability-AI/sd3-ref/blob/master/sd3_impls.py). BasicSR RGB values in [0,1] are converted to [-1,1] at the encoder input and mapped back at the decoder output. Training outputs are not clamped. Encode/decode requires no diffusion latent scaling or shift.
- The posterior mean is used for reconstruction (`sample_posterior: false`); the paper does not specify stochastic posterior sampling. No KL term is added to the reported L1/perceptual/adversarial objectives.
- Adam betas are (0.9, 0.99), weight decay is zero, seed is 0, and EMA is disabled. These choices are not separately specified in the manuscript. Four GPUs × eight samples is one realization of its total batch 32.
- The six feature extractors are the supplied implementation's VGG-16-R, VGG-16, ResNet-50, `convnext_base`, CLIP `ViT-B/32`, and `swin_base_patch4_window7_224` (the paper's Swin Transformer column). IQA parameters must match these feature definitions.
- The VGG scalar discriminator is BasicSR's VGG-style discriminator at input size 256. Patch/scalar ResNet-50 and DINOv2 variants are listed explicitly in the catalog. DINOv2 here denotes the ViT-B/14 architecture initialized randomly for the discriminator study.
- Validation uses DIV2K with PSNR/SSIM for training diagnostics. These are not the manuscript's normalized NR-IQA scores. IQA training, calibration and evaluation will be supplied separately.
