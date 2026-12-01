"""CPU regression tests for M01 input masking and exact export comparison."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from early_fusion_ablation import assert_full, mask_input, verify_modes


class EarlyFusionAblationTests(unittest.TestCase):
    def test_sensor_modes_keep_model_and_input_intact(self):
        model = torch.nn.Sequential(torch.nn.Conv2d(19, 2, 1), torch.nn.BatchNorm2d(2)).eval()
        x = torch.randn(2,19,32,48)
        verify_modes(model,x,lambda m,values:m(values))
        self.assertIs(mask_input(x),x)

    def test_shape_guard(self):
        with self.assertRaises(ValueError):
            mask_input(torch.zeros(2,18,32,48))

    def test_full_requires_exact_files_and_records_delta(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            a,b=(root / name for name in ("a","b"))
            a.mkdir()
            b.mkdir()
            report=root/"mismatch.json"
            for path in (a,b):
                np.save(path/"x.npy",np.array([.2],dtype=np.float32),allow_pickle=False)
            assert_full(a,b,["x"],report)
            np.save(b/"x.npy",np.array([.20001],dtype=np.float32),allow_pickle=False)
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                assert_full(a,b,["x"],report)
            self.assertTrue(report.is_file())
            with self.assertRaisesRegex(ValueError,"IDs"):
                assert_full(a,b,["y"],report)


if __name__=="__main__":
    unittest.main()
