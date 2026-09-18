"""Restore images with any generator from a released training configuration."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from basicsr.archs import build_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-opt', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--input', required=True, type=Path, help='LR folder for SR; HR folder for AE')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    config = yaml.safe_load(args.opt.read_text(encoding='utf-8'))
    network = build_network(config['network_g'])
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    network.load_state_dict(checkpoint['params'], strict=True)
    network.to(args.device).eval()
    paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'})
    if not paths:
        parser.error(f'No images found in {args.input}')
    args.output.mkdir(parents=True, exist_ok=True)
    window = config['network_g'].get('window_size', 1)
    scale = config['scale']
    for path in paths:
        target = args.output / f'{path.stem}.png'
        if target.exists():
            raise FileExistsError(f'Refusing to overwrite {target}')
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f'Cannot decode {path}')
        rgb = np.ascontiguousarray(bgr[..., ::-1].transpose(2, 0, 1))
        image = torch.from_numpy(rgb).float().unsqueeze(0).to(args.device) / 255
        h, w = image.shape[-2:]
        pad_h, pad_w = (-h) % window, (-w) % window
        if pad_h or pad_w:
            mode = 'reflect' if h > pad_h and w > pad_w else 'replicate'
            image = F.pad(image, (0, pad_w, 0, pad_h), mode=mode)
        with torch.no_grad():
            output = network(image)[0, :, :h * scale, :w * scale]
        output = output.clamp(0, 1).mul(255).round().byte().cpu().permute(1, 2, 0).numpy()
        if not cv2.imwrite(str(target), output[..., ::-1]):
            raise OSError(f'Cannot write {target}')
        print(target)


if __name__ == '__main__':
    main()
