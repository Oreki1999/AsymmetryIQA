# Paper experiment configurations

**[Prepare DIV2K: sub_crop → LMDB → check](DATA_PREPARATION.md)** · [Training guide](TRAINING.md)

Configurations for *Assessment-Optimization Asymmetry in Perceptual Image Restoration*.
Each configuration is linked to its table or figure below. Training parameters are listed
in the YAML files and summarized here; additional details are in the
[implementation notes](TRAINING.md#implementation-notes).

## Experiment coverage

| Model | Perceptual backbones | Objectives | Main configs | Additional configs | Paper |
| --- | --- | --- | ---: | ---: | --- |
| SwinIR x4 | 6 | 4 | 24 | 1 L1 + 2 scalar + 18 patch/weight | Table 2, Table 5, Figure 10 |
| HAT x4 | 6 | 4 | 24 | 1 L1 | Table 3, Table A.1 |
| SRResNet x4 | 6 | 4 | 24 | 1 L1 | Table 3, Table A.2 |
| SD3 AE x1 | 6 | 2 | 12 | 1 L1 initialization | Table 3, Table A.3 |

There are **108 distinct YAML files**: 104 second-stage experiments and 4 L1 initialization stages.
Table 5 and Figure 10 share their patch-discriminator
configurations at weight 5e-3; the VGG scalar entry reuses the SwinIR full-objective configuration.
The AE L1 configuration prepares its initialization checkpoint; Table A.3 reports only the two second-stage objectives.

## Reading an objective

| Filename component | Paper label | Losses |
| --- | --- | --- |
| `l1` | L1 baseline | Reconstruction only |
| `perceptual` | Per. | DISTS-style perceptual objective |
| `l1_perceptual` | Rec.+Per. | L1 + perceptual |
| `perceptual_gan` | Per.+Adv. | Perceptual + adversarial |
| `l1_perceptual_gan` | Rec.+Per.+Adv. | L1 + perceptual + adversarial |

`vgg_random` is frozen random VGG-16; `swin` is the manuscript's Swin Transformer column.
The actual Swin loss default is `swin_base_patch4_window7_224`; ConvNeXt uses `convnext_base`,
and the CLIP perceptual loss uses `ViT-B/32`. `x4` is super-resolution; `x1` is reconstruction.

## SwinIR — Table 2

L1 initialization / baseline: [configuration](../custom_options/swinir/train_swinir_x4_l1.yml).

| Backbone | Per. | Rec.+Per. | Per.+Adv. | Rec.+Per.+Adv. |
| --- | --- | --- | --- | --- |
| VGG-16-R | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_vgg_random.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_vgg_random.yml) | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_gan_vgg_random.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg_random.yml) |
| VGG-16 | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_vgg.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_vgg.yml) | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_gan_vgg.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg.yml) |
| ResNet-50 | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_resnet50.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_resnet50.yml) | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_gan_resnet50.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_resnet50.yml) |
| ConvNeXt | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_convnext.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_convnext.yml) | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_gan_convnext.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_convnext.yml) |
| CLIP-ViT | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_clip_vit.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_clip_vit.yml) | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_gan_clip_vit.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_clip_vit.yml) |
| Swin Transformer | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_swin.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_swin.yml) | [YAML](../custom_options/swinir/train_swinir_x4_perceptual_gan_swin.yml) | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_swin.yml) |

## HAT — Tables 3 and A.1

L1 initialization / baseline: [configuration](../custom_options/hat/train_hat_x4_l1.yml).

| Backbone | Per. | Rec.+Per. | Per.+Adv. | Rec.+Per.+Adv. |
| --- | --- | --- | --- | --- |
| VGG-16-R | [YAML](../custom_options/hat/train_hat_x4_perceptual_vgg_random.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_vgg_random.yml) | [YAML](../custom_options/hat/train_hat_x4_perceptual_gan_vgg_random.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_gan_vgg_random.yml) |
| VGG-16 | [YAML](../custom_options/hat/train_hat_x4_perceptual_vgg.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_vgg.yml) | [YAML](../custom_options/hat/train_hat_x4_perceptual_gan_vgg.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_gan_vgg.yml) |
| ResNet-50 | [YAML](../custom_options/hat/train_hat_x4_perceptual_resnet50.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_resnet50.yml) | [YAML](../custom_options/hat/train_hat_x4_perceptual_gan_resnet50.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_gan_resnet50.yml) |
| ConvNeXt | [YAML](../custom_options/hat/train_hat_x4_perceptual_convnext.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_convnext.yml) | [YAML](../custom_options/hat/train_hat_x4_perceptual_gan_convnext.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_gan_convnext.yml) |
| CLIP-ViT | [YAML](../custom_options/hat/train_hat_x4_perceptual_clip_vit.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_clip_vit.yml) | [YAML](../custom_options/hat/train_hat_x4_perceptual_gan_clip_vit.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_gan_clip_vit.yml) |
| Swin Transformer | [YAML](../custom_options/hat/train_hat_x4_perceptual_swin.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_swin.yml) | [YAML](../custom_options/hat/train_hat_x4_perceptual_gan_swin.yml) | [YAML](../custom_options/hat/train_hat_x4_l1_perceptual_gan_swin.yml) |

## SRResNet — Tables 3 and A.2

L1 initialization / baseline: [configuration](../custom_options/srresnet/train_srresnet_x4_l1.yml).

| Backbone | Per. | Rec.+Per. | Per.+Adv. | Rec.+Per.+Adv. |
| --- | --- | --- | --- | --- |
| VGG-16-R | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_vgg_random.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_vgg_random.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_vgg_random.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_vgg_random.yml) |
| VGG-16 | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_vgg.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_vgg.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_vgg.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_vgg.yml) |
| ResNet-50 | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_resnet50.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_resnet50.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_resnet50.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_resnet50.yml) |
| ConvNeXt | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_convnext.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_convnext.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_convnext.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_convnext.yml) |
| CLIP-ViT | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_clip_vit.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_clip_vit.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_clip_vit.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_clip_vit.yml) |
| Swin Transformer | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_swin.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_swin.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_swin.yml) | [YAML](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_swin.yml) |

## AE — Tables 3 and A.3

L1 initialization (not a reported Table A.3 result): [configuration](../custom_options/ae/train_ae_x1_l1.yml).

| Backbone | Rec.+Per. | Rec.+Per.+Adv. |
| --- | --- | --- |
| VGG-16-R | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_vgg_random.yml) | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_gan_vgg_random.yml) |
| VGG-16 | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_vgg.yml) | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_gan_vgg.yml) |
| ResNet-50 | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_resnet50.yml) | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_gan_resnet50.yml) |
| ConvNeXt | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_convnext.yml) | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_gan_convnext.yml) |
| CLIP-ViT | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_clip_vit.yml) | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_gan_clip_vit.yml) |
| Swin Transformer | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_swin.yml) | [YAML](../custom_options/ae/train_ae_x1_l1_perceptual_gan_swin.yml) |

## Discriminator comparison — Table 5 / Figures 9 and 11

All entries use SwinIR with L1 + VGG perceptual loss and GAN weight 5e-3.
“Scalar” corresponds to the manuscript's vanilla discriminator head.

| Discriminator backbone | Scalar | Patch |
| --- | --- | --- |
| VGG | [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-3.yml) |
| ResNet-50 | [YAML](../custom_options/swinir/discriminator/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_scalar.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-3.yml) |
| DINOv2 | [YAML](../custom_options/swinir/discriminator/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_scalar.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-3.yml) |

Without adversarial supervision: [YAML](../custom_options/swinir/train_swinir_x4_l1_perceptual_vgg.yml).

## Adversarial weight — Figure 10

| Patch discriminator | 5e-4 | 1e-3 | 5e-3 | 1e-2 | 5e-2 | 1e-1 |
| --- | --- | --- | --- | --- | --- | --- |
| vgg_patch | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-4.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-3.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-3.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-2.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-2.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-1.yml) |
| resnet50_patch | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-4.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-3.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-3.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-2.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-2.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-1.yml) |
| dinov2_patch | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-4.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-3.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-3.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-2.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-2.yml) | [YAML](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-1.yml) |

## Exact training parameters

Batch size is **per GPU**; total batch under DDP is world size × batch per GPU.
The checked-in configuration is 4 GPUs × 8 = 32. A dash means the corresponding loss/optimizer is absent.
Perceptual losses use coefficient 1 in these configurations.

<details>
<summary>Expand parameters for all 108 configurations</summary>

| Configuration | Iterations | LR G / D | GPUs × batch | L1 / GAN weight | EMA |
| --- | ---: | --- | --- | --- | --- |
| [ae_x1_l1](../custom_options/ae/train_ae_x1_l1.yml) | 100000 | 0.0002 / — | 4 × 8 | 1.0 / — | 0 |
| [ae_x1_l1_perceptual_clip_vit](../custom_options/ae/train_ae_x1_l1_perceptual_clip_vit.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [ae_x1_l1_perceptual_convnext](../custom_options/ae/train_ae_x1_l1_perceptual_convnext.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [ae_x1_l1_perceptual_gan_clip_vit](../custom_options/ae/train_ae_x1_l1_perceptual_gan_clip_vit.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [ae_x1_l1_perceptual_gan_convnext](../custom_options/ae/train_ae_x1_l1_perceptual_gan_convnext.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [ae_x1_l1_perceptual_gan_resnet50](../custom_options/ae/train_ae_x1_l1_perceptual_gan_resnet50.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [ae_x1_l1_perceptual_gan_swin](../custom_options/ae/train_ae_x1_l1_perceptual_gan_swin.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [ae_x1_l1_perceptual_gan_vgg](../custom_options/ae/train_ae_x1_l1_perceptual_gan_vgg.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [ae_x1_l1_perceptual_gan_vgg_random](../custom_options/ae/train_ae_x1_l1_perceptual_gan_vgg_random.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [ae_x1_l1_perceptual_resnet50](../custom_options/ae/train_ae_x1_l1_perceptual_resnet50.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [ae_x1_l1_perceptual_swin](../custom_options/ae/train_ae_x1_l1_perceptual_swin.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [ae_x1_l1_perceptual_vgg](../custom_options/ae/train_ae_x1_l1_perceptual_vgg.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [ae_x1_l1_perceptual_vgg_random](../custom_options/ae/train_ae_x1_l1_perceptual_vgg_random.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [hat_x4_l1](../custom_options/hat/train_hat_x4_l1.yml) | 100000 | 0.0002 / — | 4 × 8 | 1.0 / — | 0 |
| [hat_x4_l1_perceptual_clip_vit](../custom_options/hat/train_hat_x4_l1_perceptual_clip_vit.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [hat_x4_l1_perceptual_convnext](../custom_options/hat/train_hat_x4_l1_perceptual_convnext.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [hat_x4_l1_perceptual_gan_clip_vit](../custom_options/hat/train_hat_x4_l1_perceptual_gan_clip_vit.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [hat_x4_l1_perceptual_gan_convnext](../custom_options/hat/train_hat_x4_l1_perceptual_gan_convnext.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [hat_x4_l1_perceptual_gan_resnet50](../custom_options/hat/train_hat_x4_l1_perceptual_gan_resnet50.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [hat_x4_l1_perceptual_gan_swin](../custom_options/hat/train_hat_x4_l1_perceptual_gan_swin.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [hat_x4_l1_perceptual_gan_vgg](../custom_options/hat/train_hat_x4_l1_perceptual_gan_vgg.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [hat_x4_l1_perceptual_gan_vgg_random](../custom_options/hat/train_hat_x4_l1_perceptual_gan_vgg_random.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [hat_x4_l1_perceptual_resnet50](../custom_options/hat/train_hat_x4_l1_perceptual_resnet50.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [hat_x4_l1_perceptual_swin](../custom_options/hat/train_hat_x4_l1_perceptual_swin.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [hat_x4_l1_perceptual_vgg](../custom_options/hat/train_hat_x4_l1_perceptual_vgg.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [hat_x4_l1_perceptual_vgg_random](../custom_options/hat/train_hat_x4_l1_perceptual_vgg_random.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [hat_x4_perceptual_clip_vit](../custom_options/hat/train_hat_x4_perceptual_clip_vit.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [hat_x4_perceptual_convnext](../custom_options/hat/train_hat_x4_perceptual_convnext.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [hat_x4_perceptual_gan_clip_vit](../custom_options/hat/train_hat_x4_perceptual_gan_clip_vit.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [hat_x4_perceptual_gan_convnext](../custom_options/hat/train_hat_x4_perceptual_gan_convnext.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [hat_x4_perceptual_gan_resnet50](../custom_options/hat/train_hat_x4_perceptual_gan_resnet50.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [hat_x4_perceptual_gan_swin](../custom_options/hat/train_hat_x4_perceptual_gan_swin.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [hat_x4_perceptual_gan_vgg](../custom_options/hat/train_hat_x4_perceptual_gan_vgg.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [hat_x4_perceptual_gan_vgg_random](../custom_options/hat/train_hat_x4_perceptual_gan_vgg_random.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [hat_x4_perceptual_resnet50](../custom_options/hat/train_hat_x4_perceptual_resnet50.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [hat_x4_perceptual_swin](../custom_options/hat/train_hat_x4_perceptual_swin.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [hat_x4_perceptual_vgg](../custom_options/hat/train_hat_x4_perceptual_vgg.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [hat_x4_perceptual_vgg_random](../custom_options/hat/train_hat_x4_perceptual_vgg_random.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [srresnet_x4_l1](../custom_options/srresnet/train_srresnet_x4_l1.yml) | 100000 | 0.0002 / — | 4 × 8 | 1.0 / — | 0 |
| [srresnet_x4_l1_perceptual_clip_vit](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_clip_vit.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [srresnet_x4_l1_perceptual_convnext](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_convnext.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [srresnet_x4_l1_perceptual_gan_clip_vit](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_clip_vit.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [srresnet_x4_l1_perceptual_gan_convnext](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_convnext.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [srresnet_x4_l1_perceptual_gan_resnet50](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_resnet50.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [srresnet_x4_l1_perceptual_gan_swin](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_swin.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [srresnet_x4_l1_perceptual_gan_vgg](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_vgg.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [srresnet_x4_l1_perceptual_gan_vgg_random](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_gan_vgg_random.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [srresnet_x4_l1_perceptual_resnet50](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_resnet50.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [srresnet_x4_l1_perceptual_swin](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_swin.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [srresnet_x4_l1_perceptual_vgg](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_vgg.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [srresnet_x4_l1_perceptual_vgg_random](../custom_options/srresnet/train_srresnet_x4_l1_perceptual_vgg_random.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [srresnet_x4_perceptual_clip_vit](../custom_options/srresnet/train_srresnet_x4_perceptual_clip_vit.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [srresnet_x4_perceptual_convnext](../custom_options/srresnet/train_srresnet_x4_perceptual_convnext.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [srresnet_x4_perceptual_gan_clip_vit](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_clip_vit.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [srresnet_x4_perceptual_gan_convnext](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_convnext.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [srresnet_x4_perceptual_gan_resnet50](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_resnet50.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [srresnet_x4_perceptual_gan_swin](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_swin.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [srresnet_x4_perceptual_gan_vgg](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_vgg.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [srresnet_x4_perceptual_gan_vgg_random](../custom_options/srresnet/train_srresnet_x4_perceptual_gan_vgg_random.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [srresnet_x4_perceptual_resnet50](../custom_options/srresnet/train_srresnet_x4_perceptual_resnet50.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [srresnet_x4_perceptual_swin](../custom_options/srresnet/train_srresnet_x4_perceptual_swin.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [srresnet_x4_perceptual_vgg](../custom_options/srresnet/train_srresnet_x4_perceptual_vgg.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [srresnet_x4_perceptual_vgg_random](../custom_options/srresnet/train_srresnet_x4_perceptual_vgg_random.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_dinov2_scalar](../custom_options/swinir/discriminator/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_scalar.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_resnet50_scalar](../custom_options/swinir/discriminator/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_scalar.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-1](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-1.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.1 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-2](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-2.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.01 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-3](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_1e-3.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.001 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-2](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-2.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.05 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-3](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-3.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-4](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_dinov2_patch_5e-4.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.0005 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-1](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-1.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.1 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-2](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-2.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.01 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-3](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_1e-3.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.001 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-2](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-2.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.05 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-3](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-3.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-4](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_resnet50_patch_5e-4.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.0005 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-1](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-1.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.1 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-2](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-2.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.01 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-3](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_1e-3.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.001 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-2](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-2.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.05 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-3](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-3.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-4](../custom_options/swinir/gan_weight/train_swinir_x4_l1_perceptual_vgg_gan_vgg_patch_5e-4.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.0005 | 0 |
| [swinir_x4_l1](../custom_options/swinir/train_swinir_x4_l1.yml) | 100000 | 0.0002 / — | 4 × 8 | 1.0 / — | 0 |
| [swinir_x4_l1_perceptual_clip_vit](../custom_options/swinir/train_swinir_x4_l1_perceptual_clip_vit.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [swinir_x4_l1_perceptual_convnext](../custom_options/swinir/train_swinir_x4_l1_perceptual_convnext.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [swinir_x4_l1_perceptual_gan_clip_vit](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_clip_vit.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_gan_convnext](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_convnext.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_gan_resnet50](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_resnet50.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_gan_swin](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_swin.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_gan_vgg](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_gan_vgg_random](../custom_options/swinir/train_swinir_x4_l1_perceptual_gan_vgg_random.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | 0.01 / 0.005 | 0 |
| [swinir_x4_l1_perceptual_resnet50](../custom_options/swinir/train_swinir_x4_l1_perceptual_resnet50.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [swinir_x4_l1_perceptual_swin](../custom_options/swinir/train_swinir_x4_l1_perceptual_swin.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [swinir_x4_l1_perceptual_vgg](../custom_options/swinir/train_swinir_x4_l1_perceptual_vgg.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [swinir_x4_l1_perceptual_vgg_random](../custom_options/swinir/train_swinir_x4_l1_perceptual_vgg_random.yml) | 400000 | 0.0002 / — | 4 × 8 | 0.01 / — | 0 |
| [swinir_x4_perceptual_clip_vit](../custom_options/swinir/train_swinir_x4_perceptual_clip_vit.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [swinir_x4_perceptual_convnext](../custom_options/swinir/train_swinir_x4_perceptual_convnext.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [swinir_x4_perceptual_gan_clip_vit](../custom_options/swinir/train_swinir_x4_perceptual_gan_clip_vit.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [swinir_x4_perceptual_gan_convnext](../custom_options/swinir/train_swinir_x4_perceptual_gan_convnext.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [swinir_x4_perceptual_gan_resnet50](../custom_options/swinir/train_swinir_x4_perceptual_gan_resnet50.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [swinir_x4_perceptual_gan_swin](../custom_options/swinir/train_swinir_x4_perceptual_gan_swin.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [swinir_x4_perceptual_gan_vgg](../custom_options/swinir/train_swinir_x4_perceptual_gan_vgg.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [swinir_x4_perceptual_gan_vgg_random](../custom_options/swinir/train_swinir_x4_perceptual_gan_vgg_random.yml) | 400000 | 0.0002 / 0.0002 | 4 × 8 | — / 0.005 | 0 |
| [swinir_x4_perceptual_resnet50](../custom_options/swinir/train_swinir_x4_perceptual_resnet50.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [swinir_x4_perceptual_swin](../custom_options/swinir/train_swinir_x4_perceptual_swin.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [swinir_x4_perceptual_vgg](../custom_options/swinir/train_swinir_x4_perceptual_vgg.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |
| [swinir_x4_perceptual_vgg_random](../custom_options/swinir/train_swinir_x4_perceptual_vgg_random.yml) | 400000 | 0.0002 / — | 4 × 8 | — / — | 0 |

</details>

## Required local weights

Paths are relative to the project root. Five [IQA parameter files](IQA_WEIGHTS.md) are included;
VGG-16-R parameters must be supplied separately. Generator checkpoints come from L1 initialization.
Pretrained feature backbones from torchvision/timm/CLIP are additional dependencies.

| Path | Configuration count |
| --- | ---: |
| `experiments/train_ae_x1_l1/models/net_g_100000.pth` | 12 |
| `experiments/train_hat_x4_l1/models/net_g_100000.pth` | 24 |
| `experiments/train_srresnet_x4_l1/models/net_g_100000.pth` | 24 |
| `experiments/train_swinir_x4_l1/models/net_g_100000.pth` | 44 |
| `weights/iqa/clip_vit.pt` | 14 |
| `weights/iqa/convnext.pt` | 14 |
| `weights/iqa/resnet50.pt` | 14 |
| `weights/iqa/swin.pt` | 14 |
| `weights/iqa/vgg.pt` | 34 |
| `weights/iqa/vgg_random.pt` | 14 |

## Update the catalog

```bash
python scripts/generate_experiment_catalog.py
python scripts/generate_experiment_catalog.py --check
```

The checker validates matrix completeness, names, losses, classes, the paper learning rate, batch size,
iteration counts, schedule, initialization, adversarial weights, AE pairing, and documentation freshness.
