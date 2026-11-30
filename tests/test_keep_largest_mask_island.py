import importlib.util
import unittest
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location(
    "vts_keep_largest_mask_island_test",
    Path(__file__).parents[1] / "py" / "VTS_Keep_Largest_Mask_Island.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class KeepLargestMaskIslandTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.VTS_Keep_Largest_Mask_Island()

    def test_registration_and_threshold_options(self):
        self.assertIs(MODULE.NODE_CLASS_MAPPINGS["VTS Keep Largest Mask Island"], type(self.node))
        self.assertEqual(MODULE.NODE_DISPLAY_NAME_MAPPINGS["VTS Keep Largest Mask Island"],
                         "Keep Largest Mask Island VTS")
        threshold = self.node.INPUT_TYPES()["required"]["threshold"]
        self.assertEqual(threshold[0], "FLOAT")
        self.assertEqual((threshold[1]["default"], threshold[1]["min"], threshold[1]["max"]),
                         (0.5, 0.0, 1.0))
        mask = torch.tensor([[[0.5, 0.51, 0.0, 0.8]]])
        self.assertTrue(torch.equal(self.node.keep_largest(mask)[0],
                                    torch.tensor([[[0.0, 0.51, 0.0, 0.0]]])))
        self.assertTrue(torch.equal(self.node.keep_largest(mask, 0.51)[0],
                                    torch.tensor([[[0.0, 0.0, 0.0, 0.8]]])))

    def test_diagonal_connectivity_and_original_soft_values(self):
        mask = torch.tensor([[[0.7, 0, 0, 0, 0.9],
                              [0, 0.8, 0, 0, 0.6],
                              [0, 0, 0.55, 0, 0]]], dtype=torch.float64)
        expected = torch.tensor([[[0.7, 0, 0, 0, 0],
                                  [0, 0.8, 0, 0, 0],
                                  [0, 0, 0.55, 0, 0]]], dtype=torch.float64)
        original = mask.clone()
        result = self.node.keep_largest(mask)[0]
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.equal(mask, original))
        self.assertEqual((result.shape, result.dtype, result.device),
                         (mask.shape, mask.dtype, mask.device))

    def test_each_frame_processed_independently_and_ties_choose_first(self):
        mask = torch.tensor([[[0.8, 0.9, 0, 0.7, 0.7],
                              [0, 0, 0, 0, 0]],
                             [[0.8, 0, 0, 0.7, 0.9],
                              [0, 0, 0, 0, 0]]])
        expected = torch.tensor([[[0.8, 0.9, 0, 0, 0],
                                  [0, 0, 0, 0, 0]],
                                 [[0, 0, 0, 0.7, 0.9],
                                  [0, 0, 0, 0, 0]]])
        self.assertTrue(torch.equal(self.node.keep_largest(mask)[0], expected))

    def test_empty_and_no_qualifying_pixels(self):
        for mask in (torch.zeros((0, 2, 3)), torch.zeros((2, 2, 3)),
                     torch.full((1, 2, 3), 0.5)):
            with self.subTest(shape=mask.shape, count=mask.numel()):
                result = self.node.keep_largest(mask)[0]
                self.assertTrue(torch.equal(result, torch.zeros_like(mask)))
                self.assertEqual((result.shape, result.dtype, result.device),
                                 (mask.shape, mask.dtype, mask.device))

    def test_invalid_dimensions(self):
        with self.assertRaisesRegex(ValueError, "BHW"):
            self.node.keep_largest(torch.zeros((2, 2)))


if __name__ == "__main__":
    unittest.main()
