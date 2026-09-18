# basicsr/models/vae_model.py
import torch
from collections import OrderedDict
import os
import os.path as osp
from tqdm import tqdm

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.models.base_model import BaseModel
from basicsr.utils import get_root_logger
from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.metrics import calculate_metric
from basicsr.utils import imwrite, tensor2img

@MODEL_REGISTRY.register()
class VAEModel(BaseModel):
    """Plain VAE model.

    Uses PairedImageDataset but only 'gt' as both input and target.
    Supports L1, perceptual and KL loss.
    """

    def __init__(self, opt):
        super().__init__(opt)

        # ---- define net_g (VAE) ----
        self.net_g = build_network(opt['network_g'])
        self.net_g = self.model_to_device(self.net_g)
        self.print_network(self.net_g)

        # ---- load pretrain ----
        load_path = opt['path'].get('pretrain_network_g', None)
        if load_path is not None:
            logger = get_root_logger()
            logger.info(f'Loading net_g from {load_path}')
            self.load_network(
                self.net_g,
                load_path,
                strict=opt['path'].get('strict_load_g', True),
                param_key='params',
            )

        if self.is_train:
            self.net_g.train()
            self.init_training_settings()
        else:
            self.net_g.eval()

    def init_training_settings(self):
        train_opt = self.opt['train']

        # ---- EMA (optional) ----
        self.ema_decay = train_opt.get('ema_decay', 0)
        if self.ema_decay > 0:
            logger = get_root_logger()
            logger.info(f'Use Exponential Moving Average with decay: {self.ema_decay}')
            self.net_g_ema = build_network(self.opt['network_g']).to(self.device)
            load_path = self.opt['path'].get('pretrain_network_g', None)
            if load_path is not None:
                # try to load ema params if exist, otherwise normal params
                self.load_network(
                    self.net_g_ema,
                    load_path,
                    self.opt['path'].get('strict_load_g', True),
                    self.opt['path'].get('param_key_ema', 'params_ema'),
                )
            else:
                self.model_ema(0)  # copy net_g weights
            self.net_g_ema.eval()

        # ---- losses ----
        if train_opt.get('pixel_opt'):
            self.cri_pix = build_loss(train_opt['pixel_opt']).to(self.device)
        else:
            self.cri_pix = None

        if train_opt.get('perceptual_opt'):
            self.cri_perceptual = build_loss(train_opt['perceptual_opt']).to(self.device)
        else:
            self.cri_perceptual = None

        # KL weight
        self.kl_weight = train_opt.get('kl_weight', 1.0)

        # ---- optimizer & scheduler ----
        optim_type = train_opt['optim_g'].pop('type')
        self.optimizer_g = self.get_optimizer(
            optim_type,
            self.net_g.parameters(),
            **train_opt['optim_g'],
        )
        self.optimizers.append(self.optimizer_g)
        self.setup_schedulers()

    # ----------------- basic funcs -----------------
    # def feed_data(self, data):
    #     """Use only GT as both input and target."""
    #     self.gt = data['gt'].to(self.device)
    #     # for compatibility, still keep lq
    #     self.lq = self.gt

    def feed_data(self, data):
        """Use only GT as both input and target, and center-crop to img_size."""
        self.gt = data['gt'].to(self.device)

        # 从 network_g 配置里拿 img_size（例如 256）
        img_size = self.opt['network_g'].get('img_size', None)
        if img_size is not None:
            _, _, H, W = self.gt.size()
            # 只有在大小不等于 img_size 时才裁剪
            if H != img_size or W != img_size:
                # 中心裁剪成 img_size x img_size
                top = max(0, (H - img_size) // 2)
                left = max(0, (W - img_size) // 2)
                bottom = top + img_size
                right = left + img_size
                self.gt = self.gt[:, :, top:bottom, left:right]

        # 为了兼容，lq 就直接等于 gt
        self.lq = self.gt

    def _kl_loss(self, mu, logvar):
        """Standard VAE KL divergence loss."""
        # KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        # net_g forward with latent outputs
        self.output, mu, logvar = self.net_g(self.gt, return_latent=True)

        l_g_total = 0
        loss_dict = OrderedDict()

        # pixel loss
        if self.cri_pix:
            l_g_pix = self.cri_pix(self.output, self.gt)
            l_g_total += l_g_pix
            loss_dict['l_g_pix'] = l_g_pix

        # perceptual loss
        if self.cri_perceptual:
            l_g_percep, l_g_style = self.cri_perceptual(self.output, self.gt)
            if l_g_percep is not None:
                l_g_total += l_g_percep
                loss_dict['l_g_percep'] = l_g_percep
            if l_g_style is not None:
                l_g_total += l_g_style
                loss_dict['l_g_style'] = l_g_style

        # KL loss
        l_kl = self._kl_loss(mu, logvar) * self.kl_weight
        l_g_total += l_kl
        loss_dict['l_g_kl'] = l_kl

        l_g_total.backward()
        self.optimizer_g.step()

        # EMA update
        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

        self.log_dict = self.reduce_loss_dict(loss_dict)

    @torch.no_grad()
    def test(self):
        # use ema for testing if available
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            net_g = self.net_g_ema
        else:
            self.net_g.eval()
            net_g = self.net_g

        self.output = net_g(self.gt, return_latent=False)

        # keep training mode if needed
        if hasattr(self, 'net_g_ema'):
            self.net_g.train()
        else:
            self.net_g.train()

    def get_current_visuals(self):
        out_dict = OrderedDict()
        out_dict['gt'] = self.gt.detach().cpu()
        out_dict['output'] = self.output.detach().cpu()
        return out_dict

# ----------------- validation -----------------
    @torch.no_grad()
    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        """Non-distributed validation."""

        # eval 模式
        self.net_g.eval()
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()

        val_opt = self.opt.get('val', {})
        metrics_opt = val_opt.get('metrics', None)
        with_metrics = metrics_opt is not None

        if with_metrics:
            self.metric_results = {
                metric: 0.0 for metric in metrics_opt.keys()
            }

        dataset_name = dataloader.dataset.opt.get('name', 'val')
        save_img_root = self.opt['path'].get('visualization', None)

        pbar = tqdm(total=len(dataloader), unit='image')
        for idx, val_data in enumerate(dataloader):
            # 只用 gt
            self.feed_data(val_data)
            self.test()
            visuals = self.get_current_visuals()
            gt = visuals['gt']
            output = visuals['output']

            # 转成 numpy 图像（HWC, [0,255], uint8）
            gt_img = tensor2img(gt)
            output_img = tensor2img(output)

            # image name
            if 'gt_path' in val_data:
                img_name = osp.splitext(osp.basename(val_data['gt_path'][0]))[0]
            elif 'lq_path' in val_data:
                img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            else:
                img_name = f'{idx:08d}'

            # 保存图片（如果需要）
            if save_img and save_img_root is not None:
                save_dir = osp.join(save_img_root, dataset_name)
                os.makedirs(save_dir, exist_ok=True)
                save_img_path = osp.join(save_dir, f'{img_name}_{current_iter}.png')
                imwrite(output_img, save_img_path)

            # 计算 metric
            if with_metrics:
                for name, opt_ in metrics_opt.items():
                    # ⚠ 这里一定要用 'img' / 'img2' 这两个 key
                    metric_data = {'img': output_img, 'img2': gt_img}
                    self.metric_results[name] += calculate_metric(metric_data, opt_)

            pbar.update(1)
        pbar.close()

        # 求平均
        if with_metrics:
            num_images = idx + 1
            for k in self.metric_results.keys():
                self.metric_results[k] /= num_images
            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

        # 恢复 train 模式
        if hasattr(self, 'net_g_ema'):
            self.net_g.train()
            self.net_g_ema.eval()
        else:
            self.net_g.train()

    def dist_validation(self, dataloader, current_iter, tb_logger, save_img):
        # 简单起见，直接走 non-dist 版本
        self.nondist_validation(dataloader, current_iter, tb_logger, save_img)

    def save(self, epoch, current_iter):
        if hasattr(self, 'net_g_ema'):
            self.save_network(
                [self.net_g, self.net_g_ema],
                'net_g',
                current_iter,
                param_key=['params', 'params_ema'],
            )
        else:
            self.save_network(self.net_g, 'net_g', current_iter)
        self.save_training_state(epoch, current_iter)
