"""SD3's 16-channel AutoencoderKL, exposed as a BasicSR image-to-image network."""
import torch.nn as nn
import torch.nn.functional as F

from basicsr.utils.registry import ARCH_REGISTRY


@ARCH_REGISTRY.register()
class SD3Autoencoder(nn.Module):
    """Train the SD3 VAE architecture on RGB images in [0, 1].

    Architecture: Stability-AI/sd3-ref, VAEEncoder and VAEDecoder.
    Initialization is random; BasicSR loads the stage-one checkpoint for stage two.
    The posterior mode is the default for this reconstruction experiment. No KL
    penalty is added, since it is not part of the manuscript's objectives.
    """

    def __init__(self, sample_posterior=False, gradient_checkpointing=False):
        super().__init__()
        from diffusers import AutoencoderKL

        self.vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            act_fn="silu",
            latent_channels=16,
            norm_num_groups=32,
            sample_size=256,
            scaling_factor=1.5305,
            shift_factor=0.0609,
            use_quant_conv=False,
            use_post_quant_conv=False,
            mid_block_add_attention=True,
            force_upcast=True,
        )
        self.sample_posterior = sample_posterior
        if gradient_checkpointing:
            self.vae.enable_gradient_checkpointing()

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError('SD3Autoencoder expects a BCHW RGB tensor.')
        h, w = x.shape[-2:]
        pad_h, pad_w = (-h) % 8, (-w) % 8
        if pad_h or pad_w:
            mode = 'reflect' if h > pad_h and w > pad_w else 'replicate'
            x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        # Diffusion latent scaling/shift is not applied in an encode/decode round trip.
        reconstruction = self.vae(
            x * 2 - 1,
            sample_posterior=self.sample_posterior and self.training,
        ).sample
        # Do not clamp here: the reconstruction/perceptual losses need gradients.
        return ((reconstruction + 1) / 2)[..., :h, :w]
