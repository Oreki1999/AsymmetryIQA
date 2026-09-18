# IQA weights

Included: `vgg.pt`, `resnet50.pt`, `convnext.pt`, `clip_vit.pt` and `swin.pt`.

These files contain frozen float32 alpha/beta tensors, totaling 154,744 bytes. VGG uses the 1200-iteration checkpoint selected by the restoration training configurations. ResNet records `iter=150`; ConvNeXt, CLIP-ViT and Swin record `iter=50`.

[Parameter format and backbone details](../../docs/IQA_WEIGHTS.md) · [Checksums](manifest.json)

The VGG-16-R parameter file is not yet included.
