import numpy as np
import torch
import timm
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import LOSS_REGISTRY
from .iqa_weights import load_iqa_weights

@LOSS_REGISTRY.register()
class DISTS_Swin_Loss(nn.Module):
    def __init__(self,
                 model_name: str = "swin_base_patch4_window7_224",
                 pretrained: bool = True,
                 img_size: int = 256,
                 load_weights: bool = True,
                 weights_path: str = None):
        super().__init__()

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=img_size,
        )
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)


        self.chns = [3, 128, 256, 512, 1024]

        total_c = sum(self.chns)
        self.alpha = nn.Parameter(torch.randn(1, total_c, 1).normal_(0.1, 0.01))
        self.beta  = nn.Parameter(torch.randn(1, total_c, 1).normal_(0.1, 0.01))

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1,-1,1,1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1,-1,1,1))

        if load_weights:
            load_iqa_weights(self, weights_path)

    def _extract_features(self, x: torch.Tensor):
        x = (x - self.mean) / self.std
        feats = self.backbone(x)

        processed = []
        for f in feats:
            # if channels-last → switch to NCHW
            if f.shape[1] < f.shape[-1]:
                f = f.permute(0, 3, 1, 2).contiguous()
            processed.append(F.relu(f).view(f.size(0), f.size(1), -1))

        flat = x.view(x.size(0), x.size(1), -1)
        return [flat] + processed


    def forward(self, img_x, img_y, require_grad=True, batch_average=True):
        assert img_x.shape == img_y.shape, "Input images must share shape"
        ctx = torch.enable_grad() if require_grad else torch.no_grad()

        with ctx:
            xs, ys = self._extract_features(img_x), self._extract_features(img_y)
            dist1 = dist2 = 0.0
            c1 = c2 = 1e-6

            w_sum = self.alpha.sum() + self.beta.sum()
            alpha = torch.split(self.alpha / w_sum, self.chns, dim=1)
            beta  = torch.split(self.beta  / w_sum, self.chns, dim=1)

            for i in range(len(self.chns)):
                x_mu = xs[i].mean(2, keepdim=True)
                y_mu = ys[i].mean(2, keepdim=True)

                S1 = (2 * x_mu * y_mu + c1) / (x_mu.pow(2) + y_mu.pow(2) + c1)
                dist1 += (alpha[i] * S1).sum(1, keepdim=True)

                x_var = (xs[i] - x_mu).pow(2).mean(2, keepdim=True)
                y_var = (ys[i] - y_mu).pow(2).mean(2, keepdim=True)
                cov   = (xs[i] * ys[i]).mean(2, keepdim=True) - x_mu * y_mu

                S2 = (2 * cov + c2) / (x_var + y_var + c2)
                dist2 += (beta[i] * S2).sum(1, keepdim=True)

            style = None
            score = 1 - (dist1 + dist2)
            if batch_average:
                score = score.mean()
            return score, style

@LOSS_REGISTRY.register()
class DISTS_ConvNeXT_Loss(nn.Module):
    """
    DISTS metric implemented with a ConvNeXT backbone (timm).
    The backbone outputs four stage features; we prepend a
    flattened raw image tensor, resulting in five feature sets.
    """
    def __init__(
        self,
        model_name: str = "convnext_base",
        pretrained: bool = True,
        load_weights: bool = True,
        weights_path: str | None = None,
    ):
        super().__init__()

        # ----- 1. build ConvNeXT backbone -----
        # features_only=True makes the model return a list of feature maps
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,      # return stage outputs
            out_indices=(0, 1, 2, 3) # 4 stages
        )
        self.backbone.eval()        # freeze BN / LN statistics

        # channel list for α, β (prepend 3 for RGB flatten)
        stage_channels = self.backbone.feature_info.channels()  # e.g. [128, 256, 512, 1024]
        self.chns = [3] + stage_channels
        self.block_num = len(self.chns)  # 5 blocks (flatten + 4 stages)

        # ----- 2. freeze backbone -----
        for p in self.backbone.parameters():
            p.requires_grad = False

        # ----- 3. dataset mean / std (ImageNet) -----
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, -1, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, -1, 1, 1))

        # Alpha/beta are frozen after loading author parameters.
        total_channels = sum(self.chns)
        self.register_parameter("alpha", nn.Parameter(torch.randn(1, total_channels, 1)))
        self.register_parameter("beta",  nn.Parameter(torch.randn(1, total_channels, 1)))
        self.alpha.data.normal_(0.1, 0.01)
        self.beta.data.normal_(0.1, 0.01)

        # optionally load pretrained α / β weights
        if load_weights:
            load_iqa_weights(self, weights_path)

    # -------------------------------------------------------------

    def _extract_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Normalize, forward through backbone, relu & flatten each stage,
        then prepend flattened RGB image tensor.
        """
        # normalise
        x_norm = (x - self.mean) / self.std
        # backbone outputs: list of 4 tensors (B, C, H, W)
        feats = self.backbone(x_norm)
        # relu + flatten spatial dims
        feats = [F.relu(f).view(f.size(0), f.size(1), -1) for f in feats]
        # original image flatten
        flat = x.view(x.size(0), x.size(1), -1)
        return [flat] + feats  # len == block_num

    # -------------------------------------------------------------

    def forward(
        self,
        img_x: torch.Tensor,
        img_y: torch.Tensor,
        require_grad: bool = True,
        batch_average: bool = True,
    ) -> torch.Tensor:
        # basic shape check
        assert img_x.shape == img_y.shape, "Input images must have the same shape"

        # choose grad / no-grad mode
        if require_grad:
            x_feats = self._extract_features(img_x)
            y_feats = self._extract_features(img_y)
        else:
            with torch.no_grad():
                x_feats = self._extract_features(img_x)
                y_feats = self._extract_features(img_y)

        # DISTS computation
        dist1, dist2 = 0.0, 0.0
        c1, c2 = 1e-6, 1e-6

        w_sum = self.alpha.sum() + self.beta.sum()
        alpha = torch.split(self.alpha / w_sum, self.chns, dim=1)
        beta  = torch.split(self.beta  / w_sum, self.chns, dim=1)

        for i in range(self.block_num):
            # mean / var along spatial dimension
            x_mean = x_feats[i].mean(2, keepdim=True)
            y_mean = y_feats[i].mean(2, keepdim=True)

            S1 = (2 * x_mean * y_mean + c1) / (x_mean.pow(2) + y_mean.pow(2) + c1)
            dist1 += (alpha[i] * S1).sum(1, keepdim=True)

            x_var = (x_feats[i] - x_mean).pow(2).mean(2, keepdim=True)
            y_var = (y_feats[i] - y_mean).pow(2).mean(2, keepdim=True)
            xy_cov = (x_feats[i] * y_feats[i]).mean(2, keepdim=True) - x_mean * y_mean

            S2 = (2 * xy_cov + c2) / (x_var + y_var + c2)
            dist2 += (beta[i] * S2).sum(1, keepdim=True)

        score = 1 - (dist1 + dist2)  # higher is more different
        style = None
        if batch_average:
            score = score.mean()
        return score, style
