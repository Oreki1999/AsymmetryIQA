"""CPU tests for training interfaces, using synthetic data and local weights."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

import cv2
import lmdb
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import yaml

from basicsr.archs.sd3_ae_arch import SD3Autoencoder
from basicsr.data.paired_image_dataset import PairedImageDataset
from basicsr.losses.gan_loss import GANLoss
from basicsr.losses.iqa_weights import load_iqa_weights
from basicsr.losses.iqa_rand_loss import DISTS_rand_Loss
from basicsr.models.relativistic_gan_model import RelativisticGANModel

ROOT = Path(__file__).resolve().parents[2]
torch.set_num_threads(2)


class TestSD3Autoencoder(unittest.TestCase):
    def test_full_sd3_architecture_backward_and_padding(self):
        torch.manual_seed(9)
        model = SD3Autoencoder(gradient_checkpointing=True)
        self.assertEqual(model.vae.config.latent_channels, 16)
        self.assertEqual(tuple(model.vae.config.block_out_channels), (128, 256, 512, 512))
        self.assertIsNone(model.vae.quant_conv)
        self.assertIsNone(model.vae.post_quant_conv)
        image = torch.rand(1, 3, 17, 25, requires_grad=True)
        normalized_inputs = []
        hook = model.vae.encoder.register_forward_pre_hook(
            lambda module, args: normalized_inputs.append(args[0].detach()))
        output = model(image)
        hook.remove()
        self.assertEqual(output.shape, image.shape)
        self.assertEqual(normalized_inputs[0].shape[-2:], (24, 32))
        torch.testing.assert_close(normalized_inputs[0][..., :17, :25], image.detach() * 2 - 1)
        (output - image.detach()).abs().mean().backward()
        for grad in (image.grad, model.vae.encoder.conv_in.weight.grad, model.vae.decoder.conv_out.weight.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(image.detach()), model(image.detach()), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 1, 8, 8))
        self.assertIn('vae.encoder.conv_in.weight', model.state_dict())


class TestRelativisticGAN(unittest.TestCase):
    def test_adversarial_update_matches_batch_mean_equation(self):
        torch.manual_seed(2)
        model = object.__new__(RelativisticGANModel)
        model.net_g = nn.Conv2d(3, 3, 1)
        model.net_d = nn.Conv2d(3, 1, 1)
        model.lq, model.gt = torch.rand(2, 3, 5, 7), torch.rand(2, 3, 5, 7)
        model.cri_pix = model.cri_perceptual = None
        model.cri_gan = GANLoss('vanilla', loss_weight=0.005)
        model.optimizer_g = torch.optim.Adam(model.net_g.parameters(), lr=2e-4)
        model.optimizer_d = torch.optim.Adam(model.net_d.parameters(), lr=2e-4)
        model.net_d_iters, model.net_d_init_iters, model.ema_decay = 1, 0, 0
        model.reduce_loss_dict = lambda values: values
        with torch.no_grad():
            real = model.net_d(model.gt)
            fake = model.net_d(model.net_g(model.lq))
            expected = 0.005 * (
                F.binary_cross_entropy_with_logits(real - fake.mean(0, keepdim=True), torch.zeros_like(real)) +
                F.binary_cross_entropy_with_logits(fake - real.mean(0, keepdim=True), torch.ones_like(fake))) / 2
        g_before, d_before = model.net_g.weight.detach().clone(), model.net_d.weight.detach().clone()
        model.optimize_parameters(1)
        torch.testing.assert_close(model.log_dict['l_g_gan'], expected)
        self.assertFalse(torch.equal(model.net_g.weight, g_before))
        self.assertFalse(torch.equal(model.net_d.weight, d_before))
        self.assertTrue(all(torch.isfinite(value) for value in model.log_dict.values()))

    def test_validation_with_and_without_window_padding(self):
        class Upscale(nn.Module):
            def forward(self, image):
                return F.interpolate(image, scale_factor=4, mode='nearest')
        model = object.__new__(RelativisticGANModel)
        model.net_g = Upscale()
        model.lq = torch.rand(1, 3, 9, 11)
        for window in (1, 8, 16):
            model.opt = {'network_g': {'window_size': window}, 'scale': 4}
            model.test()
            self.assertTrue(model.net_g.training)
            torch.testing.assert_close(model.output, model.net_g(model.lq))


class TestIQAParameters(unittest.TestCase):
    def test_parameter_format_freezing_and_bad_files(self):
        module = nn.Module()
        module.alpha = nn.Parameter(torch.zeros(1, 3, 1))
        module.beta = nn.Parameter(torch.zeros(1, 3, 1))
        state = {'alpha': torch.ones(1, 3, 1), 'beta': torch.full((1, 3, 1), 2.)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.pt'
            for content in (state, {'model_state_dict': state}):
                torch.save(content, path)
                load_iqa_weights(module, path)
                torch.testing.assert_close(module.alpha, state['alpha'])
                self.assertFalse(module.alpha.requires_grad)
                self.assertFalse(module.beta.requires_grad)
            torch.save({'alpha': torch.ones(2), 'beta': state['beta']}, path)
            with self.assertRaises(ValueError):
                load_iqa_weights(module, path)
            torch.save({'alpha': state['alpha'] * float('nan'), 'beta': state['beta']}, path)
            with self.assertRaises(ValueError):
                load_iqa_weights(module, path)
            with self.assertRaises(FileNotFoundError):
                load_iqa_weights(module, path.with_name('missing.pt'))

    def test_random_vgg_seed_is_independent_of_generator_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'vgg_random.pt'
            params = {'alpha': torch.ones(1, 1475, 1, 1), 'beta': torch.ones(1, 1475, 1, 1)}
            torch.save(params, path)
            with self.assertRaises(ValueError):
                DISTS_rand_Loss(weights_path=path)
            params['backbone_seed'] = 37
            torch.save(params, path)
            torch.manual_seed(1)
            first = DISTS_rand_Loss(weights_path=path)
            expected = first.stage1[0].weight.detach().clone()
            del first
            torch.manual_seed(999)
            second = DISTS_rand_Loss(weights_path=path)
            torch.testing.assert_close(second.stage1[0].weight, expected, rtol=0, atol=0)
            image = torch.rand(1, 3, 32, 32, requires_grad=True)
            score, _ = second(image, torch.rand_like(image))
            score.backward()
            self.assertGreater(image.grad.abs().sum().item(), 0)
            self.assertTrue(all(not p.requires_grad for p in second.parameters()))


class TestAEData(unittest.TestCase):
    def test_same_hr_lmdb_for_input_and_target(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'hr.lmdb'
            array = np.arange(272 * 280 * 3, dtype=np.uint8).reshape(272, 280, 3)
            _, encoded = cv2.imencode('.png', array)
            with lmdb.open(str(database), map_size=10 * 1024**2) as env:
                with env.begin(write=True) as txn:
                    txn.put(b'0001', encoded.tobytes())
            (database / 'meta_info.txt').write_text('0001.png (272,280,3) 1\n')
            opt = {'dataroot_lq': str(database), 'dataroot_gt': str(database),
                   'io_backend': {'type': 'lmdb'}, 'phase': 'train', 'scale': 1,
                   'gt_size': 256, 'use_hflip': True, 'use_rot': True}
            dataset = PairedImageDataset(copy.deepcopy(opt))
            sample = dataset[0]
            self.assertEqual(sample['lq'].shape, (3, 256, 256))
            torch.testing.assert_close(sample['lq'], sample['gt'], rtol=0, atol=0)
            clients = dataset.file_client.client._client
            self.assertIs(clients['lq'], clients['gt'])
            clients['gt'].close()


class TestPaperMatrix(unittest.TestCase):
    def test_complete_paper_protocol_and_catalog(self):
        spec = importlib.util.spec_from_file_location('catalog', ROOT / 'scripts/generate_experiment_catalog.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        expected, configs = module.validate()
        self.assertEqual(len(configs), 108)
        self.assertEqual(module.render_catalog(expected, configs),
                         (ROOT / 'docs/EXPERIMENTS.md').read_text(encoding='utf-8'))
        for path, config in configs.items():
            init = config['path']['pretrain_network_g']
            if init:
                stage1 = ROOT / 'custom_options' / path.split('/')[1] / (init.split('/')[1] + '.yml')
                self.assertEqual(config['network_g'], yaml.safe_load(stage1.read_text())['network_g'])


if __name__ == '__main__':
    unittest.main()
