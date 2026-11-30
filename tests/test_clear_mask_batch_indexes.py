import importlib.util
import unittest
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location(
    "vts_clear_mask_batch_indexes_test",
    Path(__file__).parents[1] / "py" / "VTS_Clear_Mask_Batch_Indexes.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ClearMaskBatchIndexesTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.VTS_Clear_Mask_Batch_Indexes()

    def assert_cleared(self, indexes, selected, size=50):
        mask = torch.arange(1, size * 4 + 1, dtype=torch.float64).reshape(size, 2, 2)
        original = mask.clone()
        result = self.node.clear(mask, indexes)[0]
        expected = original.clone()
        expected[list(selected)] = 0
        self.assertTrue(torch.equal(result, expected))
        self.assertTrue(torch.equal(mask, original))
        self.assertEqual(result.shape, mask.shape)
        self.assertEqual(result.dtype, mask.dtype)
        self.assertEqual(result.device, mask.device)

    def test_example(self):
        self.assert_cleared("4 - 16, 43, -4 - -1", set(range(4, 17)) | {43} | set(range(46, 50)))

    def test_negative_mixed_reversed_and_overlapping_ranges(self):
        self.assert_cleared("-1, -4--1, 3--4, 7-2, 3, 2-4", set(range(2, 10)), size=10)

    def test_whitespace_duplicates_and_out_of_order(self):
        self.assert_cleared(" \n 8 \t,\n 5 \t- \n 3, 8, 4-6 ", {3, 4, 5, 6, 8}, size=10)

    def test_blank_and_empty_batch(self):
        for mask in (torch.ones((3, 2, 2)), torch.ones((0, 2, 2))):
            with self.subTest(shape=mask.shape):
                self.assertIs(self.node.clear(mask, " \t\n")[0], mask)

    def test_invalid_tokens_reported_without_mutation(self):
        for indexes, token in (
            ("1,,2", "''"), ("1,", "''"), ("x", "'x'"),
            ("1-2-3", "'1-2-3'"), ("1 2", "'1 2'"),
            ("1, 10", "'10'"), ("1, -11", "'-11'"),
            ("1, 2-100000000000000000000", "'2-100000000000000000000'"),
        ):
            with self.subTest(indexes=indexes):
                mask = torch.ones((10, 2, 2))
                original = mask.clone()
                with self.assertRaises(ValueError) as error:
                    self.node.clear(mask, indexes)
                self.assertIn(token, str(error.exception))
                self.assertTrue(torch.equal(mask, original))

    def test_nonempty_selection_on_empty_batch_is_out_of_range(self):
        with self.assertRaisesRegex(ValueError, "'0'"):
            self.node.clear(torch.ones((0, 2, 2)), "0")


if __name__ == "__main__":
    unittest.main()
