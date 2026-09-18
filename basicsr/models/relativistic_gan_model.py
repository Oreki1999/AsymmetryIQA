"""Paper adversarial objective for SwinIR, HAT, SRResNet and SD3 AE."""
import torch
import torch.nn.functional as F

from basicsr.utils.registry import MODEL_REGISTRY
from .swinirgan_model import SwinIRGANModel


@MODEL_REGISTRY.register()
class RelativisticGANModel(SwinIRGANModel):
    """Use the same RaGAN update for scalar and patch discriminators.

    The inherited update averages predictions over the minibatch, preserving
    spatial positions for patch heads. SRResNet needs no window padding; the
    SD3 adapter handles its own factor-eight padding.
    """

    def test(self):
        window = self.opt['network_g'].get('window_size', 1)
        h, w = self.lq.shape[-2:]
        pad_h, pad_w = (-h) % window, (-w) % window
        image = self.lq
        if pad_h or pad_w:
            mode = 'reflect' if h > pad_h and w > pad_w else 'replicate'
            image = F.pad(image, (0, pad_w, 0, pad_h), mode=mode)
        network = getattr(self, 'net_g_ema', self.net_g)
        was_training = network.training
        network.eval()
        try:
            with torch.no_grad():
                result = network(image)
            scale = self.opt.get('scale', 1)
            self.output = result[..., :h * scale, :w * scale]
        finally:
            network.train(was_training)
