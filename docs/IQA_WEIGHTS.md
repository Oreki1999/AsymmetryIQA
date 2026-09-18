# IQA weights

The perceptual losses use frozen DISTS-style alpha/beta parameters. Five parameter files are included in `weights/iqa/`, totaling about 151 KiB. Pretrained feature backbones are obtained separately through torchvision, timm or CLIP.

## Included checkpoints

| File | Backbone | Source `iter` | Alpha/beta shape |
| --- | --- | ---: | --- |
| `vgg.pt` | ImageNet VGG-16 | 1200 | `(1, 1475, 1, 1)` |
| `resnet50.pt` | ResNet-50, ImageNet-1K V1 | 150 | `(1, 3907, 1, 1)` |
| `convnext.pt` | timm `convnext_base` | 50 | `(1, 1923, 1)` |
| `clip_vit.pt` | CLIP `ViT-B/32` | 50 | `(1, 9219, 1)` |
| `swin.pt` | timm `swin_base_patch4_window7_224`, input 256 | 50 | `(1, 1923, 1)` |

VGG uses the 1200-iteration checkpoint referenced by the restoration training configurations. The separate VGG Stage5 comparisons use the 5000-iteration checkpoint and are not part of the included experiment matrix. The other files retain their original checkpoint counters, as listed above. These counters differ from the manuscript's stated 5000 IQA-training iterations.

Only the original alpha/beta tensors are included; backbone, optimizer and scheduler states are omitted. Source filenames, tensor shapes and SHA-256 checksums are recorded in [manifest.json](../weights/iqa/manifest.json).

## Parameter format

Each file contains two float32 tensors:

```python
{"alpha": alpha, "beta": beta}
```

The loader also accepts the original checkpoint wrapper:

```python
{"model_state_dict": {"alpha": alpha, "beta": beta}}
```

It checks tensor shapes, finite values and a nonzero joint sum. The parameters stay frozen during restoration training; gradients pass through the feature extractor to the restored image.

## VGG-16-R

`vgg_random.pt` is not included. The 14 `vgg_random` configurations require this file and cannot yet be run as provided. The original loss initializes both its features and alpha/beta randomly; the current interface expects learned weights paired with a reproducible feature initialization.

The file must contain alpha/beta tensors of shape `(1, 1475, 1, 1)` and the seed used to initialize its frozen VGG-16 features:

```python
{"alpha": alpha, "beta": beta, "backbone_seed": seed}
```

The loader reconstructs `torchvision.models.vgg16(weights=None)` in an isolated CPU RNG context. The seed and PyTorch/torchvision versions must match the original feature initialization. If that initialization depended on an earlier RNG state, the original feature weights are needed to establish the correspondence.
