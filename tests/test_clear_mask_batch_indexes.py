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


class ClearMaskListIndexesTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.VTS_Clear_Mask_List_Indexes()

    def test_registration_and_list_contract(self):
        self.assertIs(MODULE.NODE_CLASS_MAPPINGS["VTS Clear Mask List Indexes"], type(self.node))
        self.assertEqual(MODULE.NODE_DISPLAY_NAME_MAPPINGS["VTS Clear Mask List Indexes"],
                         "Clear Mask List Indexes VTS")
        self.assertTrue(self.node.INPUT_IS_LIST)
        self.assertEqual(self.node.OUTPUT_IS_LIST, (True,))

    def test_ranges_preserve_list_and_clear_complete_entries(self):
        masks = [torch.ones((2, 3), dtype=torch.float32),
                 torch.ones((2, 2, 3), dtype=torch.float64),
                 torch.ones((1, 4, 1), dtype=torch.int64),
                 torch.ones((3, 2), dtype=torch.bool),
                 torch.ones((1, 2, 2), dtype=torch.float32)]
        original = [mask.clone() for mask in masks]
        result = self.node.clear(masks, [" -1, 3-1, 2, -2--1 "])[0]
        self.assertEqual(len(result), len(masks))
        self.assertIs(result[0], masks[0])
        for index, (actual, source) in enumerate(zip(result, masks)):
            self.assertTrue(torch.equal(source, original[index]))
            self.assertEqual(actual.shape, source.shape)
            self.assertEqual(actual.dtype, source.dtype)
            self.assertEqual(actual.device, source.device)
            if index:
                self.assertTrue(torch.equal(actual, torch.zeros_like(source)))
                self.assertIsNot(actual, source)

    def test_blank_and_empty_list(self):
        for masks in ([], [torch.ones((1, 2, 2))]):
            self.assertIs(self.node.clear(masks, [" \t\n"])[0], masks)
        with self.assertRaisesRegex(ValueError, "Index token out of range: '0'"):
            self.node.clear([], ["0"])

    def test_errors_match_batch_and_leave_inputs_unchanged(self):
        masks = [torch.ones((1, 2, 2)) for _ in range(10)]
        batch = torch.ones((10, 2, 2))
        for text in ("1,,2", "1,", "x", "1-2-3", "1 2", "1, 10",
                     "1, -11", "1, 2-100000000000000000000"):
            with self.subTest(indexes=text):
                with self.assertRaises(ValueError) as batch_error:
                    MODULE.VTS_Clear_Mask_Batch_Indexes().clear(batch, text)
                with self.assertRaises(ValueError) as list_error:
                    self.node.clear(masks, [text])
                self.assertEqual(str(list_error.exception), str(batch_error.exception))
                self.assertTrue(all(torch.equal(mask, torch.ones_like(mask)) for mask in masks))


if __name__ == "__main__":
    unittest.main()
