"""Small synthetic-data tests; no BasicSR/torch import or external data required.

python -m unittest discover -s tests/test_scripts -v
"""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import lmdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/data_preparation'))
import prepare_div2k as prep


class TestPrepareDIV2K(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.hr = self.root / 'hr'
        self.lr = self.root / 'lr'
        self.hr.mkdir()
        self.lr.mkdir()
        self.low = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        self.high = np.repeat(np.repeat(self.low, 4, axis=0), 4, axis=1)
        self.write_pair()
        self.args = argparse.Namespace(hr=self.hr, lr=self.lr, output=self.root / 'prepared',
                                       crop_size=16, step=8, workers=1, compression=3,
                                       full_images=False, map_size_gb=0.01)

    def write_pair(self, high=None):
        cv2.imwrite(str(self.hr / '0001.png'), self.high if high is None else high)
        cv2.imwrite(str(self.lr / '0001x4.png'), self.low)

    def test_crop_alignment_and_lmdb_round_trip(self):
        prep.crop(self.args)
        hr_folder = self.args.output / 'DIV2K_train_HR_sub'
        lr_folder = self.args.output / 'DIV2K_train_LR_bicubic_X4_sub'
        pairs = prep.paired_paths(hr_folder, lr_folder)
        self.assertEqual(len(pairs), 12)
        for _, hr_path, lr_path in pairs:
            hi, lo = prep.read_pair(hr_path, lr_path)
            np.testing.assert_array_equal(hi[::4, ::4], lo)
            self.assertEqual(hi.shape, (16, 16, 3))
        self.args.hr = self.args.lr = None
        prep.create_lmdb(self.args)
        prep.check_lmdb(self.args)
        hr_db, _ = prep.lmdb_names(self.args.output)
        with lmdb.open(str(hr_db), readonly=True, lock=False) as env:
            with env.begin() as txn:
                self.assertEqual(txn.stat()['entries'], 12)

    def test_original_images_modcrop_and_normalize_keys(self):
        self.write_pair(np.pad(self.high, ((0, 1), (0, 3), (0, 0))))
        self.args.full_images = True
        prep.create_lmdb(self.args)
        prep.check_lmdb(self.args)
        _, lr_db = prep.lmdb_names(self.args.output, True)
        self.assertTrue((lr_db / 'meta_info.txt').read_text().startswith('0001.png (8,10,3)'))

    def test_overwrite_refused(self):
        prep.crop(self.args)
        with self.assertRaises(FileExistsError):
            prep.crop(self.args)

    def test_lmdb_overwrite_refused(self):
        self.args.full_images = True
        prep.create_lmdb(self.args)
        with self.assertRaises(FileExistsError):
            prep.create_lmdb(self.args)

    def test_unpaired_keys_rejected(self):
        (self.lr / '0001x4.png').rename(self.lr / '0002x4.png')
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            prep.crop(self.args)
        self.assertFalse(self.args.output.exists())

    def test_duplicate_normalized_key_rejected(self):
        cv2.imwrite(str(self.lr / '0001.png'), self.low)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            prep.paired_paths(self.hr, self.lr)

    def test_bad_scale_rejected(self):
        self.write_pair(self.high[:-4])
        with self.assertRaisesRegex(ValueError, 'Expected x4 pair'):
            prep.crop(self.args)

    def test_bad_crop_and_stride_rejected(self):
        self.args.crop_size = 15
        with self.assertRaisesRegex(ValueError, 'multiples of 4'):
            prep.crop(self.args)
        self.args.crop_size, self.args.step = 16, 20
        with self.assertRaisesRegex(ValueError, 'step'):
            prep.crop(self.args)

    def test_small_images_rejected(self):
        self.args.crop_size = 512
        with self.assertRaisesRegex(ValueError, 'smaller than crop'):
            prep.crop(self.args)

    def test_invalid_png_rejected(self):
        (self.hr / '0001.png').write_bytes(b'not a PNG')
        with self.assertRaisesRegex(ValueError, 'readable'):
            prep.crop(self.args)

    def test_worker_errors_propagate(self):
        self.args.workers = 2
        self.write_pair(self.high[:-4])
        with self.assertRaisesRegex(ValueError, 'Expected x4 pair'):
            prep.crop(self.args)

    def test_check_detects_corrupt_lmdb(self):
        self.args.full_images = True
        prep.create_lmdb(self.args)
        _, lr_db = prep.lmdb_names(self.args.output, True)
        with lmdb.open(str(lr_db)) as env:
            with env.begin(write=True) as txn:
                txn.put(b'0001', b'not a PNG')
        with self.assertRaisesRegex(ValueError, 'Invalid x4 pair'):
            prep.check_lmdb(self.args)


if __name__ == '__main__':
    unittest.main()
