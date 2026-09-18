"""Load DISTS-style alpha/beta parameters without feature backbone weights."""
from collections.abc import Mapping
from pathlib import Path

import torch


def read_iqa_weights(path):
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(
            f'IQA parameter file not found: {path}. See docs/IQA_WEIGHTS.md; '
            'the paper configurations require the parameters supplied by the authors.')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f'{path}: expected a dictionary of alpha/beta tensors.')
    state = checkpoint.get('model_state_dict', checkpoint)
    if not isinstance(state, Mapping):
        raise ValueError(f'{path}: model_state_dict must be a dictionary.')
    return checkpoint, state


def load_iqa_weights(module, path):
    _, state = read_iqa_weights(path)
    with torch.no_grad():
        for name in ('alpha', 'beta'):
            target = getattr(module, name)
            value = state.get(name)
            if not isinstance(value, torch.Tensor) or value.shape != target.shape:
                shape = getattr(value, 'shape', None)
                raise ValueError(f'{path}: {name} shape {shape}, expected {tuple(target.shape)}.')
            if not torch.isfinite(value).all():
                raise ValueError(f'{path}: {name} contains non-finite values.')
            target.copy_(value)
            target.requires_grad_(False)
        total = module.alpha.sum() + module.beta.sum()
        if not torch.isfinite(total) or total.abs() < 1e-12:
            raise ValueError(f'{path}: alpha + beta must have a finite, nonzero sum.')
