"""Prepare paired DIV2K x4 crops and BasicSR-compatible LMDBs without importing torch.

Run from the repository root. See docs/DATA_PREPARATION.md for commands.
The crop defaults follow server_extract_subimages.py: HR 512/256, LR 128/64.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def image_index(folder, lr=False):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f'Image directory does not exist: {folder}')
    images = {}
    for path in sorted(folder.glob('*.png')):
        key = path.stem
        if lr and key.endswith('x4'):
            key = key[:-2]
        if key in images:
            raise ValueError(f'Duplicate image key {key} in {folder}')
        images[key] = path
    if not images:
        raise ValueError(f'No PNG images in {folder}')
    return images


def paired_paths(hr_folder, lr_folder):
    hr, lr = image_index(hr_folder), image_index(lr_folder, lr=True)
    if hr.keys() != lr.keys():
        raise ValueError(f'Unpaired images: missing LR {sorted(hr.keys() - lr.keys())[:5]}, '
                         f'missing HR {sorted(lr.keys() - hr.keys())[:5]}')
    return [(key, hr[key], lr[key]) for key in sorted(hr)]


def read_pair(hr_path, lr_path):
    import cv2
    hr = cv2.imread(str(hr_path), cv2.IMREAD_UNCHANGED)
    lr = cv2.imread(str(lr_path), cv2.IMREAD_UNCHANGED)
    for path, img in ((hr_path, hr), (lr_path, lr)):
        if img is None or img.ndim != 3 or img.shape[2] != 3 or str(img.dtype) != 'uint8':
            raise ValueError(f'Expected a readable 8-bit RGB PNG: {path}')
    h, w = lr.shape[:2]
    # Official LR dimensions may require modcropping the HR bottom/right edge.
    if not (0 <= hr.shape[0] - 4 * h < 4 and 0 <= hr.shape[1] - 4 * w < 4):
        raise ValueError(f'Expected x4 pair: {hr_path} {hr.shape}, {lr_path} {lr.shape}')
    return hr[:4 * h, :4 * w], lr


def positions(length, size, step):
    if length < size:
        raise ValueError(f'Image dimension {length} is smaller than crop size {size}')
    starts = list(range(0, length - size + 1, step))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def crop_pair(job):
    import cv2
    key, hr_path, lr_path, hr_out, lr_out, crop_size, step, compression = job
    hr, lr = read_pair(hr_path, lr_path)
    index = 0
    # One LR grid defines both crops, including the final overlapping edge crop.
    for y in positions(lr.shape[0], crop_size // 4, step // 4):
        for x in positions(lr.shape[1], crop_size // 4, step // 4):
            index += 1
            name = f'{key}_s{index:03d}.png'
            for folder, img in ((hr_out, hr[4*y:4*y+crop_size, 4*x:4*x+crop_size]),
                                (lr_out, lr[y:y+crop_size//4, x:x+crop_size//4])):
                if not cv2.imwrite(str(folder / name), img, [cv2.IMWRITE_PNG_COMPRESSION, compression]):
                    raise OSError(f'Could not write {folder / name}')
    return index


def fresh_outputs(paths):
    for path in paths:
        if path.exists():
            raise FileExistsError(f'Output already exists: {path}. Choose a new output root.')


def crop(args):
    if args.crop_size <= 0 or args.step <= 0 or args.step > args.crop_size:
        raise ValueError('Require 0 < step <= crop-size')
    if args.crop_size % 4 or args.step % 4:
        raise ValueError('HR crop-size and step must be multiples of 4')
    if args.workers < 1:
        raise ValueError('workers must be positive')
    pairs = paired_paths(args.hr, args.lr)
    hr_out = args.output / 'DIV2K_train_HR_sub'
    lr_out = args.output / 'DIV2K_train_LR_bicubic_X4_sub'
    fresh_outputs((hr_out, lr_out))
    hr_out.mkdir(parents=True)
    lr_out.mkdir(parents=True)
    jobs = [(key, hr, lr, hr_out, lr_out, args.crop_size, args.step, args.compression)
            for key, hr, lr in pairs]
    if args.workers == 1:
        total = sum(map(crop_pair, jobs))
    else:
        # Iterating map propagates worker errors; failures cannot report success.
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            total = sum(pool.map(crop_pair, jobs))
    print(f'Wrote {total} aligned pairs from {len(pairs)} images to {args.output}')


def lmdb_names(root, full_images=False):
    suffix = '' if full_images else '_sub'
    return (root / f'DIV2K_train_HR{suffix}.lmdb',
            root / f'DIV2K_train_LR_bicubic_X4{suffix}.lmdb')


def create_lmdb(args):
    import cv2
    import lmdb
    hr_folder = args.hr or args.output / 'DIV2K_train_HR_sub'
    lr_folder = args.lr or args.output / 'DIV2K_train_LR_bicubic_X4_sub'
    if args.full_images and (args.hr is None or args.lr is None):
        raise ValueError('--full-images requires --hr and --lr pointing to original images')
    pairs = paired_paths(hr_folder, lr_folder)
    outputs = lmdb_names(args.output, args.full_images)
    fresh_outputs(outputs)
    if args.map_size_gb is not None and args.map_size_gb <= 0:
        raise ValueError('map-size-gb must be positive')
    # Encoded PNG sizes vary; allow an explicit override for unusual datasets.
    estimated = max(1024**3, sum(p.stat().st_size for pair in pairs for p in pair[1:]) * 10)
    map_size = int(args.map_size_gb * 1024**3) if args.map_size_gb else estimated
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = [[], []]
    with lmdb.open(str(outputs[0]), map_size=map_size) as hr_env, \
            lmdb.open(str(outputs[1]), map_size=map_size) as lr_env:
        with hr_env.begin(write=True) as hr_txn, lr_env.begin(write=True) as lr_txn:
            for key, hr_path, lr_path in pairs:
                imgs = read_pair(hr_path, lr_path)
                for idx, (img, txn) in enumerate(zip(imgs, (hr_txn, lr_txn))):
                    ok, encoded = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if not ok:
                        raise OSError(f'Could not encode {key}')
                    txn.put(key.encode('ascii'), encoded.tobytes())
                    h, w, c = img.shape
                    metadata[idx].append(f'{key}.png ({h},{w},{c}) 1\n')
    for output, lines in zip(outputs, metadata):
        (output / 'meta_info.txt').write_text(''.join(lines), encoding='utf-8')
    print(f'Wrote {len(pairs)} pairs and meta_info.txt to {outputs[0]} and {outputs[1]}')


def check_lmdb(args):
    import cv2
    import lmdb
    import numpy as np
    paths = lmdb_names(args.output, args.full_images)
    declared = []
    for path in paths:
        lines = (path / 'meta_info.txt').read_text(encoding='utf-8').splitlines()
        keys = [line.split('.png ')[0] for line in lines]
        if not keys or len(keys) != len(set(keys)):
            raise ValueError(f'Empty or duplicate meta_info keys in {path}')
        declared.append(set(key.encode('ascii') for key in keys))
    if declared[0] != declared[1]:
        raise ValueError('HR/LR meta_info keys differ')
    with lmdb.open(str(paths[0]), readonly=True, lock=False) as hr_env, \
            lmdb.open(str(paths[1]), readonly=True, lock=False) as lr_env:
        with hr_env.begin() as hr_txn, lr_env.begin() as lr_txn:
            for txn, expected in zip((hr_txn, lr_txn), declared):
                if set(txn.cursor().iternext(values=False)) != expected:
                    raise ValueError('LMDB contents and meta_info keys differ')
            for key in sorted(declared[0]):
                hr = cv2.imdecode(np.frombuffer(hr_txn.get(key), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                lr = cv2.imdecode(np.frombuffer(lr_txn.get(key), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if hr is None or lr is None or hr.shape[:2] != (4 * lr.shape[0], 4 * lr.shape[1]):
                    raise ValueError(f'Invalid x4 pair: {key!r}')
    print(f'Validated {len(declared[0])} LMDB pairs: matching keys, decodable images, x4 dimensions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('crop', help='Extract aligned HR/LR x4 subimages')
    p.add_argument('--hr', type=Path, default=Path('datasets/DIV2K/DIV2K_train_HR'))
    p.add_argument('--lr', type=Path, default=Path('datasets/DIV2K/DIV2K_train_LR_bicubic/X4'))
    p.add_argument('--output', type=Path, default=Path('datasets/DIV2K'))
    p.add_argument('--crop-size', type=int, default=512, help='HR crop size (LR = HR / 4)')
    p.add_argument('--step', type=int, default=256, help='HR stride (LR = HR / 4)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--compression', type=int, choices=range(10), default=3)
    p.set_defaults(func=crop)
    p = sub.add_parser('lmdb', help='Pack paired PNGs and write meta_info.txt')
    p.add_argument('--hr', type=Path)
    p.add_argument('--lr', type=Path)
    p.add_argument('--output', type=Path, default=Path('datasets/DIV2K'))
    p.add_argument('--full-images', action='store_true', help='Optional full-image LMDB export (paper YAMLs use subimages)')
    p.add_argument('--map-size-gb', type=float, help='Maximum LMDB size per database')
    p.set_defaults(func=create_lmdb)
    p = sub.add_parser('check', help='Decode and check every LMDB pair')
    p.add_argument('--output', type=Path, default=Path('datasets/DIV2K'))
    p.add_argument('--full-images', action='store_true')
    p.set_defaults(func=check_lmdb)
    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
