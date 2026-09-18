from torch import nn as nn
import timm
import torch
from torch.nn import functional as F
from torch.nn.utils import spectral_norm
import math

from basicsr.utils.registry import ARCH_REGISTRY

@ARCH_REGISTRY.register()
class VGGStyleDiscriminator(nn.Module):
    """VGG style discriminator with input size 128 x 128 or 256 x 256.

    It is used to train SRGAN, ESRGAN, and VideoGAN.

    Args:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_feat (int): Channel number of base intermediate features.Default: 64.
    """

    def __init__(self, num_in_ch, num_feat, input_size=128):
        super(VGGStyleDiscriminator, self).__init__()
        self.input_size = input_size
        assert self.input_size == 128 or self.input_size == 256, (
            f'input size must be 128 or 256, but received {input_size}')

        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)

        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)

        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)

        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        if self.input_size == 256:
            self.conv5_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
            self.bn5_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
            self.conv5_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
            self.bn5_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)
        self.linear2 = nn.Linear(100, 1)

        # activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        assert x.size(2) == self.input_size, (f'Input size must be identical to input_size, but received {x.size()}.')

        feat = self.lrelu(self.conv0_0(x))
        feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))  # output spatial size: /2

        feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))
        feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))  # output spatial size: /4

        feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))
        feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))  # output spatial size: /8

        feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))
        feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))  # output spatial size: /16

        feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))
        feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))  # output spatial size: /32

        if self.input_size == 256:
            feat = self.lrelu(self.bn5_0(self.conv5_0(feat)))
            feat = self.lrelu(self.bn5_1(self.conv5_1(feat)))  # output spatial size: / 64

        # spatial size: (4, 4)
        feat = feat.view(feat.size(0), -1)
        feat = self.lrelu(self.linear1(feat))
        out = self.linear2(feat)
        return out


@ARCH_REGISTRY.register()
class VGGStylePatch_Discriminator(nn.Module):
    """VGG style PatchGAN discriminator for 128x128 or 256x256 inputs.

    Args:
        num_in_ch (int): input channels (default 3)
        num_feat  (int): base feature channels (default 64)
    """
    def __init__(self, num_in_ch: int, num_feat: int, input_size: int = 128):
        super().__init__()
        self.input_size = input_size
        assert self.input_size in (128, 256), f'input size must be 128 or 256, but got {input_size}'

        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)

        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)

        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)

        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)

        if self.input_size == 256:
            self.conv5_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
            self.bn5_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
            self.conv5_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
            self.bn5_1 = nn.BatchNorm2d(num_feat * 8, affine=True)
        else:
            self.conv5_0 = self.conv5_1 = self.bn5_0 = self.bn5_1 = None

        # PatchGAN head: 1x1 conv -> (N,1,H/32,W/32) for 128; (N,1,H/64,W/64) after extra block for 256,
        # both end up 4x4 with this stack.
        self.out_conv = nn.Conv2d(num_feat * 8, 1, kernel_size=1, stride=1, padding=0, bias=True)

        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        assert x.size(2) == self.input_size and x.size(3) == self.input_size, \
            f'Input must be {self.input_size}x{self.input_size}, but got {tuple(x.shape)}'

        feat = self.lrelu(self.conv0_0(x))
        feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))  # /2

        feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))
        feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))  # /4

        feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))
        feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))  # /8

        feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))
        feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))  # /16

        feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))
        feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))  # /32

        if self.input_size == 256:
            feat = self.lrelu(self.bn5_0(self.conv5_0(feat)))
            feat = self.lrelu(self.bn5_1(self.conv5_1(feat)))  # /64

        out = self.out_conv(feat)  # (N, 1, 4, 4) with given stack
        return out


@ARCH_REGISTRY.register(suffix='basicsr')
class UNetDiscriminatorSN(nn.Module):
    """Defines a U-Net discriminator with spectral normalization (SN)

    It is used in Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data.

    Arg:
        num_in_ch (int): Channel number of inputs. Default: 3.
        num_feat (int): Channel number of base intermediate features. Default: 64.
        skip_connection (bool): Whether to use skip connections between U-Net. Default: True.
    """

    def __init__(self, num_in_ch, num_feat=64, skip_connection=True):
        super(UNetDiscriminatorSN, self).__init__()
        self.skip_connection = skip_connection
        norm = spectral_norm
        # the first convolution
        self.conv0 = nn.Conv2d(num_in_ch, num_feat, kernel_size=3, stride=1, padding=1)
        # downsample
        self.conv1 = norm(nn.Conv2d(num_feat, num_feat * 2, 4, 2, 1, bias=False))
        self.conv2 = norm(nn.Conv2d(num_feat * 2, num_feat * 4, 4, 2, 1, bias=False))
        self.conv3 = norm(nn.Conv2d(num_feat * 4, num_feat * 8, 4, 2, 1, bias=False))
        # upsample
        self.conv4 = norm(nn.Conv2d(num_feat * 8, num_feat * 4, 3, 1, 1, bias=False))
        self.conv5 = norm(nn.Conv2d(num_feat * 4, num_feat * 2, 3, 1, 1, bias=False))
        self.conv6 = norm(nn.Conv2d(num_feat * 2, num_feat, 3, 1, 1, bias=False))
        # extra convolutions
        self.conv7 = norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv8 = norm(nn.Conv2d(num_feat, num_feat, 3, 1, 1, bias=False))
        self.conv9 = nn.Conv2d(num_feat, 1, 3, 1, 1)

    def forward(self, x):
        # downsample
        x0 = F.leaky_relu(self.conv0(x), negative_slope=0.2, inplace=True)
        x1 = F.leaky_relu(self.conv1(x0), negative_slope=0.2, inplace=True)
        x2 = F.leaky_relu(self.conv2(x1), negative_slope=0.2, inplace=True)
        x3 = F.leaky_relu(self.conv3(x2), negative_slope=0.2, inplace=True)

        # upsample
        x3 = F.interpolate(x3, scale_factor=2, mode='bilinear', align_corners=False)
        x4 = F.leaky_relu(self.conv4(x3), negative_slope=0.2, inplace=True)

        if self.skip_connection:
            x4 = x4 + x2
        x4 = F.interpolate(x4, scale_factor=2, mode='bilinear', align_corners=False)
        x5 = F.leaky_relu(self.conv5(x4), negative_slope=0.2, inplace=True)

        if self.skip_connection:
            x5 = x5 + x1
        x5 = F.interpolate(x5, scale_factor=2, mode='bilinear', align_corners=False)
        x6 = F.leaky_relu(self.conv6(x5), negative_slope=0.2, inplace=True)

        if self.skip_connection:
            x6 = x6 + x0

        # extra convolutions
        out = F.leaky_relu(self.conv7(x6), negative_slope=0.2, inplace=True)
        out = F.leaky_relu(self.conv8(out), negative_slope=0.2, inplace=True)
        out = self.conv9(out)

        return out


@ARCH_REGISTRY.register()
class ResNetDiscriminator(nn.Module):
    """
    ResNet-based PatchGAN discriminator (timm backbone).

    Args:
        model_name (str): timm model name, e.g., "resnet18", "resnet34", "resnet50".
        pretrained (bool): load ImageNet pretrained weights.
        use_imagenet_norm (bool): apply ImageNet mean/std normalization to inputs.
        freeze_backbone (bool): stop-grad the backbone parameters.
        head_kernel (int): patch head kernel size (1 for linear per-location; 3 mixes neighbors).
    """
    def __init__(self,
                 model_name: str = "resnet50",
                 pretrained: bool = False,
                 use_imagenet_norm: bool = False,
                 freeze_backbone: bool = False,
                 head_kernel: int = 1):
        super().__init__()

        # Create backbone with no global pooling and no classifier.
        # This ensures forward_features returns (B, C, H', W') spatial maps.
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool=''  # keep spatial feature maps
        )

        # Probe feature channel dimension using a dummy forward on CPU.
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            feat_map = self.backbone.forward_features(dummy)  # expected (B, C, H', W')
            feat_dim = feat_map.shape[1]

        # PatchGAN head: outputs (B, 1, H', W'). No sigmoid.
        pad = head_kernel // 2
        self.head = nn.Conv2d(feat_dim, 1, kernel_size=head_kernel, stride=1, padding=pad, bias=True)

        # Optionally freeze backbone parameters.
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Optional ImageNet normalization buffers.
        self.use_imagenet_norm = use_imagenet_norm
        if use_imagenet_norm:
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1))
            self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1))
        else:
            self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
            self.register_buffer("std",  torch.ones(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Optional ImageNet normalization (no-op if disabled).
        x = (x - self.mean) / (self.std + 1e-12)

        # Bypass timm.forward() (which would call forward_head); take spatial features directly.
        feat_map = self.backbone.forward_features(x)  # shape: (B, C, H', W')
        logits = self.head(feat_map)                  # shape: (B, 1, H', W')
        return logits


@ARCH_REGISTRY.register()
class ResNetScalarDiscriminator(nn.Module):
    """
    ResNet-based scalar discriminator (timm backbone).

    Args:
        model_name (str): timm model name, e.g., "resnet18", "resnet34", "resnet50".
        pretrained (bool): load ImageNet pretrained weights.
        use_imagenet_norm (bool): apply ImageNet mean/std normalization to inputs.
        freeze_backbone (bool): stop-grad the backbone parameters.
    """
    def __init__(self,
                 model_name: str = "resnet50",
                 pretrained: bool = False,
                 use_imagenet_norm: bool = False,
                 freeze_backbone: bool = False):
        super().__init__()

        # Backbone without classifier / global pool (keep spatial features).
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool=''   # forward_features returns (B, C, H', W')
        )

        # Head: GAP -> Linear -> 1 logit (shape: B, 1). No sigmoid.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(self.backbone.num_features, 1)

        # Optional: freeze backbone params.
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Optional ImageNet normalization buffers (no-op if disabled).
        self.use_imagenet_norm = use_imagenet_norm
        if use_imagenet_norm:
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        else:
            self.register_buffer("mean", torch.zeros(1, 3, 1, 1))
            self.register_buffer("std",  torch.ones(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Optional ImageNet normalization.
        x = (x - self.mean) / (self.std + 1e-12)

        # Features -> GAP -> Linear -> scalar logit.
        feat = self.backbone.forward_features(x)   # (B, C, H', W')
        feat = self.pool(feat).flatten(1)          # (B, C)
        logit = self.fc(feat)                      # (B, 1)
        return logit


@ARCH_REGISTRY.register()
class DINOv2PatchDiscriminator(nn.Module):
    def __init__(self,
                 model_name: str = "vit_base_patch14_dinov2",
                 pretrained: bool = False,
                 use_imagenet_norm: bool = False
                 ):
        super().__init__()
        self.use_imagenet_norm = use_imagenet_norm
        # Create DINOv2 backbone; img_size=256 triggers one-time pos-embed resize inside timm.
        self.backbone = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=3,
            dynamic_img_size=True,
            dynamic_img_pad=True  # keep defaults; not needed here
        )
        embed_dim = getattr(self.backbone, 'embed_dim', getattr(self.backbone, 'num_features', None))
        if embed_dim is None:
            raise RuntimeError('Cannot infer DINOv2 embed dim.')

        #head
        self.head = nn.Conv2d(embed_dim, 1, kernel_size=1, padding=0, bias=True)

        # ImageNet normalization buffers
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1), persistent=False)

    def _norm_im(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input [0,1] to ImageNet stats."""
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 256, 256)
        Returns:
            (B, 1, H', W') patch logits, e.g., ~ (B, 1, 19, 19) for patch=14 @ 256.
        """
        assert x.shape[-2:] == (256, 256), f'Expect (B,3,256,256), got {tuple(x.shape)}'
        if self.use_imagenet_norm:
            x = self._norm_im(x)

        #Get token features
        tokens = self.backbone.forward_features(x)     #(B, 1+N, C)
        patch_tokens = tokens[:, 1:, :]                #drop CLS -> (B, N, C)

        #Recover (H, W)
        H, W = 19, 19    #(19, 19) for 256/p14 padding 10px at edge
        B, N, C = patch_tokens.shape

        feat_map = patch_tokens.transpose(1, 2).contiguous().view(B, C, H, W)  #(B, C, H, W)
        out = self.head(feat_map)                                              #(B, 1, H, W)
        return out

@ARCH_REGISTRY.register()
class DINOv2ScalarDiscriminator(nn.Module):
    def __init__(self,
                 model_name: str = "vit_base_patch14_dinov2",
                 pretrained: bool = False,
                 use_imagenet_norm: bool = False):
        super().__init__()
        self.use_imagenet_norm = use_imagenet_norm

        # DINOv2 backbone; keep cls token inside backbone output, but we won't use it.
        self.backbone = timm.create_model(
            model_name=model_name,
            pretrained=pretrained,
            num_classes=0,
            in_chans=3,
            dynamic_img_size=True,
            dynamic_img_pad=True
        )
        embed_dim = getattr(self.backbone, 'embed_dim', getattr(self.backbone, 'num_features', None))
        if embed_dim is None:
            raise RuntimeError('Cannot infer DINOv2 embed dim.')

        # Head: mean over patch tokens -> linear to 1 logit
        self.head = nn.Linear(embed_dim, 1, bias=True)

        # ImageNet normalization buffers
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1), persistent=False)
        self.register_buffer('std',  torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1), persistent=False)

    def _norm_im(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize input [0,1] to ImageNet stats."""
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 256, 256)
        Returns:
            (B, 1) scalar logits.
        """
        assert x.shape[-2:] == (256, 256), f'Expect (B,3,256,256), got {tuple(x.shape)}'
        if self.use_imagenet_norm:
            x = self._norm_im(x)

        # Backbone features: (B, 1+N, C), where tokens[:, 0] is CLS (unused here).
        tokens = self.backbone.forward_features(x)      # (B, 1+N, C)
        patch_tokens = tokens[:, 1:, :]                 # drop CLS -> (B, N, C)

        pooled = patch_tokens.mean(dim=1)               # (B, C), mean over all patch tokens
        out = self.head(pooled)                         # (B, 1)
        return out
