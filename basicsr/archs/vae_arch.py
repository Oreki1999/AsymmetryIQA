# basicsr/archs/vae_arch.py
import torch
import torch.nn as nn
from basicsr.utils.registry import ARCH_REGISTRY


class ConvBlock(nn.Module):
    """Simple Conv-BN-ReLU block used in encoder/decoder."""
    def __init__(self, in_ch, out_ch, downsample=False, upsample=False):
        super().__init__()
        stride = 2 if downsample else 1
        self.upsample = upsample

        if upsample:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            stride = 1
        else:
            self.up = None

        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.up is not None:
            x = self.up(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x


@ARCH_REGISTRY.register()
class VAE(nn.Module):
    """A simple convolutional VAE for 256x256 RGB images.

    Args:
        in_ch (int): input channels. Default: 3.
        out_ch (int): output channels. Default: 3.
        latent_dim (int): latent vector dimension. Default: 256.
        base_nf (int): base feature channels. Default: 64.
        img_size (int): training crop size (e.g., 256). Used to compute shapes.
    """

    def __init__(
        self,
        in_ch: int = 3,
        out_ch: int = 3,
        latent_dim: int = 256,
        base_nf: int = 64,
        img_size: int = 256,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.latent_dim = latent_dim
        self.base_nf = base_nf
        self.img_size = img_size

        nf = base_nf
        self.enc_blocks = nn.Sequential(
            ConvBlock(in_ch, nf, downsample=False),   # 256 x 256
            ConvBlock(nf, nf * 2, downsample=True),   # 128 x 128
            ConvBlock(nf * 2, nf * 4, downsample=True),  # 64 x 64
            ConvBlock(nf * 4, nf * 8, downsample=True),  # 32 x 32
            ConvBlock(nf * 8, nf * 8, downsample=True),  # 16 x 16 (如果输入=256)
        )

        # 这里仍然以 img_size 推一个“目标”空间尺寸
        feat_spatial = img_size // (2 ** 4)  # 256 -> 16
        self.feat_spatial = feat_spatial
        self.enc_out_ch = nf * 8

        # 新增：自适应池到 feat_spatial x feat_spatial
        self.enc_pool = nn.AdaptiveAvgPool2d((feat_spatial, feat_spatial))

        enc_flat_dim = self.enc_out_ch * feat_spatial * feat_spatial

        self.fc_mu = nn.Linear(enc_flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(enc_flat_dim, latent_dim)

        # decoder 部分不用动
        self.fc_dec = nn.Linear(latent_dim, enc_flat_dim)

        self.dec_blocks = nn.Sequential(
            ConvBlock(self.enc_out_ch, nf * 8, upsample=False),  # 16 x 16
            ConvBlock(nf * 8, nf * 8, upsample=True),            # 32 x 32
            ConvBlock(nf * 8, nf * 4, upsample=True),            # 64 x 64
            ConvBlock(nf * 4, nf * 2, upsample=True),            # 128 x 128
            ConvBlock(nf * 2, nf, upsample=True),                # 256 x 256
        )

        self.out_conv = nn.Conv2d(nf, out_ch, 3, padding=1)

    def encode(self, x):
        """Encode input to mu, logvar."""
        feat = self.enc_blocks(x)           # B, C, H', W'
        feat = self.enc_pool(feat)          # B, C, self.feat_spatial, self.feat_spatial
        feat = feat.view(feat.size(0), -1)  # B, C*feat_spatial*feat_spatial
        mu = self.fc_mu(feat)
        logvar = self.fc_logvar(feat)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """Reparameterization trick."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def decode(self, z):
        """Decode latent vector z to image."""
        feat = self.fc_dec(z)
        feat = feat.view(
            feat.size(0),
            self.enc_out_ch,
            self.feat_spatial,
            self.feat_spatial,
        )
        feat = self.dec_blocks(feat)
        out = self.out_conv(feat)
        # Let outer model handle range (e.g., using normalized images)
        out = torch.clamp(out, 0.0, 1.0)  # 或者 out = torch.sigmoid(out)
        return out

    def forward(self, x, return_latent=False):
        """Forward pass.

        If return_latent:
            returns (recon, mu, logvar)
        else:
            returns recon only.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        if return_latent:
            return recon, mu, logvar
        else:
            return recon
