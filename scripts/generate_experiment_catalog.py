"""Validate the paper experiment matrix and generate docs/EXPERIMENTS.md.

Requires PyYAML, but no torch, datasets or checkpoints. Use --check in CI.
"""
import argparse
import ast
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURES = {'swinir': 'SwinIR', 'hat': 'HAT', 'srresnet': 'MSRResNet', 'ae': 'SD3Autoencoder'}
BACKBONES = {
    'vgg_random': ('VGG-16-R', 'DISTS_rand_Loss'),
    'vgg': ('VGG-16', 'DISTS_VGG_Loss'),
    'resnet50': ('ResNet-50', 'DISTS_ResNet_Loss'),
    'convnext': ('ConvNeXt', 'DISTS_ConvNeXT_Loss'),
    'clip_vit': ('CLIP-ViT', 'DISTS_CLIP_ViT_Loss'),
    'swin': ('Swin Transformer', 'DISTS_Swin_Loss'),
}
OBJECTIVES = {
    'perceptual': 'Per.',
    'l1_perceptual': 'Rec.+Per.',
    'perceptual_gan': 'Per.+Adv.',
    'l1_perceptual_gan': 'Rec.+Per.+Adv.',
}
WEIGHTS = ('5e-4', '1e-3', '5e-3', '1e-2', '5e-2', '1e-1')
DISC_TYPES = {
    'vgg_patch': 'VGGStylePatch_Discriminator',
    'resnet50_patch': 'ResNetDiscriminator',
    'dinov2_patch': 'DINOv2PatchDiscriminator',
    'resnet50_scalar': 'ResNetScalarDiscriminator',
    'dinov2_scalar': 'DINOv2ScalarDiscriminator',
}


def config_path(arch, objective, backbone=None):
    scale = 1 if arch == 'ae' else 4
    suffix = f'_{backbone}' if backbone else ''
    return f'custom_options/{arch}/train_{arch}_x{scale}_{objective}{suffix}.yml'


def discriminator_path(disc, weight=None):
    group = 'gan_weight' if weight else 'discriminator'
    suffix = f'_{weight}' if weight else ''
    return f'custom_options/swinir/{group}/train_swinir_x4_l1_perceptual_vgg_gan_{disc}{suffix}.yml'


def expected_experiments():
    expected = {}
    for arch in ARCHITECTURES:
        objectives = ('l1_perceptual', 'l1_perceptual_gan') if arch == 'ae' else OBJECTIVES
        for objective in objectives:
            for backbone in BACKBONES:
                expected[config_path(arch, objective, backbone)] = (arch, objective, backbone, None, None)
        expected[config_path(arch, 'l1')] = (arch, 'l1', None, None, None)
    for disc in ('resnet50_scalar', 'dinov2_scalar'):
        expected[discriminator_path(disc)] = ('swinir', 'l1_perceptual_gan', 'vgg', disc, 0.005)
    for disc in ('vgg_patch', 'resnet50_patch', 'dinov2_patch'):
        for weight in WEIGHTS:
            expected[discriminator_path(disc, weight)] = ('swinir', 'l1_perceptual_gan', 'vgg', disc, float(weight))
    return expected


def registry_classes(folder, registry):
    names = set()
    for path in (ROOT / 'basicsr' / folder).glob('*.py'):
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if isinstance(node, ast.ClassDef) and any(
                    isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
                    and isinstance(d.func.value, ast.Name) and d.func.value.id == registry
                    for d in node.decorator_list):
                names.add(node.name)
    return names


def validate():
    expected = expected_experiments()
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / 'custom_options').rglob('*.yml')}
    if actual != set(expected):
        raise ValueError(f'Incomplete paper matrix. Missing: {sorted(set(expected) - actual)}; '
                         f'unexpected: {sorted(actual - set(expected))}')
    networks = registry_classes('archs', 'ARCH_REGISTRY')
    models = registry_classes('models', 'MODEL_REGISTRY')
    losses = registry_classes('losses', 'LOSS_REGISTRY')
    configs = {}
    names = set()
    for path, (arch, objective, backbone, disc, weight) in expected.items():
        c = yaml.safe_load((ROOT / path).read_text(encoding='utf-8'))
        def require(condition, message):
            if not condition:
                raise ValueError(f'{path}: {message}')
        require(c['name'] == Path(path).stem and c['name'] not in names, 'invalid or duplicate name')
        names.add(c['name'])
        require(c['network_g']['type'] == ARCHITECTURES[arch], 'wrong generator')
        require(c['scale'] == (1 if arch == 'ae' else 4), 'wrong scale')
        require(c['model_type'] in models, 'unregistered model')
        require(c['network_g']['type'] in networks, 'unregistered generator')
        t = c['train']
        baseline = objective == 'l1'
        require(c['num_gpu'] == 4 and c['datasets']['train']['batch_size_per_gpu'] == 8,
                'paper total batch size must be 32 (4 GPUs x 8)')
        require(c['datasets']['train']['gt_size'] == 256, 'paper HR crop must be 256')
        require(t['total_iter'] == (100000 if baseline else 400000), 'incorrect stage length')
        require(t['scheduler'] == {'type': 'MultiStepLR', 'gamma': 0.5,
                                  'milestones': [] if baseline else [150000, 300000, 350000, 375000]},
                'incorrect learning-rate schedule')
        for key in ('optim_g', 'optim_d'):
            if key in t:
                require(t[key]['type'] == 'Adam' and t[key]['lr'] == 0.0002,
                        'paper optimizer must be Adam with initial LR 2e-4')
        init = None if baseline else f'experiments/train_{arch}_x{c["scale"]}_l1/models/net_g_100000.pth'
        require(c['path']['pretrain_network_g'] == init, 'incorrect stage-one initialization')
        require(c['path'].get('param_key_g') == 'params', 'load the actual stage-one parameters')
        require(c['path'].get('pretrain_network_d') is None, 'discriminator must start randomly')
        require(c['datasets']['val']['name'] == 'DIV2K', 'validation must use DIV2K')
        require(set(c['val']['metrics']) == {'psnr', 'ssim'}, 'IQA evaluation is outside this release')
        require(('pixel_opt' in t) == objective.startswith('l1'), 'incorrect reconstruction objective')
        require(('perceptual_opt' in t) == (backbone is not None), 'incorrect perceptual objective')
        require(('gan_opt' in t) == objective.endswith('gan'), 'incorrect adversarial objective')
        require(('network_d' in c) == objective.endswith('gan'), 'incorrect discriminator presence')
        require(('optim_d' in t) == objective.endswith('gan'), 'incorrect discriminator optimizer')
        if backbone:
            require(t['perceptual_opt']['type'] == BACKBONES[backbone][1], 'wrong perceptual backbone')
            require(t['perceptual_opt'].get('loss_weight', 1) == 1, 'perceptual coefficient must be 1')
            require(t['perceptual_opt']['load_weights'] is True and
                    t['perceptual_opt']['weights_path'] == f'weights/iqa/{backbone}.pt',
                    'must use the matching IQA parameters')
            if backbone == 'vgg_random':
                require(t['perceptual_opt']['load_pretrained_vgg'] is False, 'VGG-16-R must be random')
        for key, value in t.items():
            if key.endswith('_opt'):
                require(value['type'] in losses, f'unregistered loss {value["type"]}')
        if 'network_d' in c:
            require(c['network_d']['type'] in networks, 'unregistered discriminator')
            require(c['model_type'] == 'RelativisticGANModel', 'paper requires relativistic average GAN')
            require(t['gan_opt']['gan_type'] == 'vanilla', 'RaGAN uses BCE-with-logits')
            require(t['gan_opt']['loss_weight'] == (weight if weight is not None else 0.005),
                    'incorrect adversarial coefficient')
            require(t['net_d_iters'] == 1 and t['net_d_init_iters'] == 0, 'G/D must update alternately')
        if 'pixel_opt' in t:
            require(t['pixel_opt']['loss_weight'] == (1 if baseline else 0.01), 'incorrect L1 coefficient')
        if disc:
            require(c['network_d']['type'] == DISC_TYPES[disc], 'wrong discriminator')
            require(t['gan_opt']['loss_weight'] == weight, 'wrong GAN weight')
            require(c['network_d'].get('pretrained', False) is False, 'discriminator must start randomly')
        if arch == 'ae':
            require(c['network_g'] == {'type': 'SD3Autoencoder', 'sample_posterior': False,
                                      'gradient_checkpointing': True}, 'incorrect SD3 AE integration')
            for dataset in c['datasets'].values():
                require(dataset['dataroot_lq'] == dataset['dataroot_gt'], 'AE input and target must be the same HR data')
                require(dataset.get('filename_tmpl', '{}') == '{}', 'AE filenames must match')
        configs[path] = c
    return expected, configs


def link(path, label='YAML'):
    return f'[{label}](../{path})'


def render_catalog(expected, configs):
    text = ['# Paper experiment configurations', '',
            '**[Prepare DIV2K: sub_crop → LMDB → check](DATA_PREPARATION.md)** · [Training guide](TRAINING.md)', '',
            'Configurations for *Assessment-Optimization Asymmetry in Perceptual Image Restoration*.',
            'Each configuration is linked to its table or figure below. Training parameters are listed',
            'in the YAML files and summarized here; additional details are in the',
            '[implementation notes](TRAINING.md#implementation-notes).', '',
            '## Experiment coverage', '',
            '| Model | Perceptual backbones | Objectives | Main configs | Additional configs | Paper |',
            '| --- | --- | --- | ---: | ---: | --- |',
            '| SwinIR x4 | 6 | 4 | 24 | 1 L1 + 2 scalar + 18 patch/weight | Table 2, Table 5, Figure 10 |',
            '| HAT x4 | 6 | 4 | 24 | 1 L1 | Table 3, Table A.1 |',
            '| SRResNet x4 | 6 | 4 | 24 | 1 L1 | Table 3, Table A.2 |',
            '| SD3 AE x1 | 6 | 2 | 12 | 1 L1 initialization | Table 3, Table A.3 |', '',
            'There are **108 distinct YAML files**: 104 second-stage experiments and 4 L1 initialization stages.',
            'Table 5 and Figure 10 share their patch-discriminator',
            'configurations at weight 5e-3; the VGG scalar entry reuses the SwinIR full-objective configuration.',
            'The AE L1 configuration prepares its initialization checkpoint; Table A.3 reports only the two second-stage objectives.', '',
            '## Reading an objective', '',
            '| Filename component | Paper label | Losses |', '| --- | --- | --- |',
            '| `l1` | L1 baseline | Reconstruction only |',
            '| `perceptual` | Per. | DISTS-style perceptual objective |',
            '| `l1_perceptual` | Rec.+Per. | L1 + perceptual |',
            '| `perceptual_gan` | Per.+Adv. | Perceptual + adversarial |',
            '| `l1_perceptual_gan` | Rec.+Per.+Adv. | L1 + perceptual + adversarial |', '',
            '`vgg_random` is frozen random VGG-16; `swin` is the manuscript\'s Swin Transformer column.',
            'The actual Swin loss default is `swin_base_patch4_window7_224`; ConvNeXt uses `convnext_base`,',
            'and the CLIP perceptual loss uses `ViT-B/32`. `x4` is super-resolution; `x1` is reconstruction.', '']
    for arch, title in (('swinir', 'SwinIR — Table 2'), ('hat', 'HAT — Tables 3 and A.1'),
                        ('srresnet', 'SRResNet — Tables 3 and A.2'), ('ae', 'AE — Tables 3 and A.3')):
        objectives = ('l1_perceptual', 'l1_perceptual_gan') if arch == 'ae' else tuple(OBJECTIVES)
        text += [f'## {title}', '']
        label = 'L1 initialization (not a reported Table A.3 result)' if arch == 'ae' else 'L1 initialization / baseline'
        text += [f'{label}: {link(config_path(arch, "l1"), "configuration")}.', '']
        text += ['| Backbone | ' + ' | '.join(OBJECTIVES[o] for o in objectives) + ' |',
                 '| --- | ' + ' | '.join('---' for _ in objectives) + ' |']
        for backbone, (label, _) in BACKBONES.items():
            text += ['| ' + label + ' | ' + ' | '.join(link(config_path(arch, o, backbone)) for o in objectives) + ' |']
        text += ['']
    text += ['## Discriminator comparison — Table 5 / Figures 9 and 11', '',
             'All entries use SwinIR with L1 + VGG perceptual loss and GAN weight 5e-3.',
             '“Scalar” corresponds to the manuscript\'s vanilla discriminator head.', '',
             '| Discriminator backbone | Scalar | Patch |', '| --- | --- | --- |',
             '| VGG | ' + link(config_path('swinir', 'l1_perceptual_gan', 'vgg')) + ' | '
             + link(discriminator_path('vgg_patch', '5e-3')) + ' |',
             '| ResNet-50 | ' + link(discriminator_path('resnet50_scalar')) + ' | '
             + link(discriminator_path('resnet50_patch', '5e-3')) + ' |',
             '| DINOv2 | ' + link(discriminator_path('dinov2_scalar')) + ' | '
             + link(discriminator_path('dinov2_patch', '5e-3')) + ' |', '',
             'Without adversarial supervision: ' + link(config_path('swinir', 'l1_perceptual', 'vgg')) + '.', '',
             '## Adversarial weight — Figure 10', '',
             '| Patch discriminator | ' + ' | '.join(WEIGHTS) + ' |',
             '| --- | ' + ' | '.join('---' for _ in WEIGHTS) + ' |']
    for disc in ('vgg_patch', 'resnet50_patch', 'dinov2_patch'):
        text += ['| ' + disc + ' | ' + ' | '.join(link(discriminator_path(disc, w)) for w in WEIGHTS) + ' |']
    text += ['', '## Exact training parameters', '',
             'Batch size is **per GPU**; total batch under DDP is world size × batch per GPU.',
             'The checked-in configuration is 4 GPUs × 8 = 32. A dash means the corresponding loss/optimizer is absent.',
             'Perceptual losses use coefficient 1 in these configurations.', '',
             '<details>', '<summary>Expand parameters for all 108 configurations</summary>', '',
             '| Configuration | Iterations | LR G / D | GPUs × batch | L1 / GAN weight | EMA |',
             '| --- | ---: | --- | --- | --- | --- |']
    for path in sorted(configs):
        c = configs[path]
        t = c['train']
        lr_d = t.get('optim_d', {}).get('lr', '—')
        pix = t.get('pixel_opt', {}).get('loss_weight', '—')
        gan = t.get('gan_opt', {}).get('loss_weight', '—')
        text += [f'| {link(path, Path(path).stem.removeprefix("train_"))} | {t["total_iter"]} '
                 f'| {t["optim_g"]["lr"]} / {lr_d} | {c["num_gpu"]} × '
                 f'{c["datasets"]["train"]["batch_size_per_gpu"]} | {pix} / {gan} | {t["ema_decay"]} |']
    text += ['', '</details>', '', '## Required local weights', '',
             'Paths are relative to the project root. Five [IQA parameter files](IQA_WEIGHTS.md) are included;',
             'VGG-16-R parameters must be supplied separately. Generator checkpoints come from L1 initialization.',
             'Pretrained feature backbones from torchvision/timm/CLIP are additional dependencies.', '',
             '| Path | Configuration count |', '| --- | ---: |']
    weights = Counter()
    for c in configs.values():
        for path in (c['path'].get('pretrain_network_g'), c['train'].get('perceptual_opt', {}).get('weights_path')):
            if path:
                weights[path] += 1
    for path, count in sorted(weights.items()):
        text += [f'| `{path}` | {count} |']
    text += ['', '## Update the catalog', '', '```bash', 'python scripts/generate_experiment_catalog.py',
             'python scripts/generate_experiment_catalog.py --check', '```', '',
             'The checker validates matrix completeness, names, losses, classes, the paper learning rate, batch size,',
             'iteration counts, schedule, initialization, adversarial weights, AE pairing, and documentation freshness.', '']
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    expected, configs = validate()
    content = render_catalog(expected, configs)
    path = ROOT / 'docs/EXPERIMENTS.md'
    if args.check:
        if not path.exists() or path.read_text(encoding='utf-8') != content:
            parser.exit(1, 'Catalog is stale; run this script without --check.\n')
        print(f'Validated {len(configs)} paper configurations and catalog freshness.')
    else:
        path.write_text(content, encoding='utf-8', newline='\n')
        print(f'Generated {path.relative_to(ROOT)} for {len(configs)} configurations.')


if __name__ == '__main__':
    main()
