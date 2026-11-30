import importlib.util
import unittest
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location(
    "vts_fill_empty_masks_test", Path(__file__).parents[1] / "py" / "VTS_Fill_Empty_Masks.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class FillEmptyMasksTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.VTS_Fill_Empty_Masks()

    def test_nearest_original_in_both_directions_and_tie(self):
        mask = torch.zeros((7, 2, 2), dtype=torch.float64)
        mask[1, 0, 0] = -2
        mask[5, 1, 1] = 3
        original = mask.clone()
        result = self.node.fill(mask)[0]
        expected = mask[torch.tensor([1, 1, 1, 1, 5, 5, 5])]
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.equal(mask, original))
        self.assertEqual(result.dtype, mask.dtype)
        self.assertEqual(result.device, mask.device)
        self.assertEqual(result.shape, mask.shape)

    def test_long_gap_does_not_cascade(self):
        mask = torch.zeros((12, 1, 1))
        mask[0] = 1
        mask[11] = 2
        result = self.node.fill(mask)[0]
        self.assertEqual(result.flatten().tolist(), [1] * 6 + [2] * 6)

    def test_all_empty_empty_batch_and_full_batch_unchanged(self):
        for mask in (torch.zeros((3, 2, 2)), torch.zeros((0, 2, 2)),
                     torch.ones((3, 2, 2))):
            with self.subTest(shape=mask.shape, values=mask.numel()):
                result = self.node.fill(mask)[0]
                self.assertTrue(torch.equal(result, mask))
                self.assertEqual(result.shape, mask.shape)
                self.assertEqual(result.dtype, mask.dtype)
                self.assertEqual(result.device, mask.device)


if __name__ == "__main__":
    unittest.main()
