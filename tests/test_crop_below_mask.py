import importlib.util
import tempfile
import sys
import unittest
from pathlib import Path
import torch

SPEC = importlib.util.spec_from_file_location(
    "vts_crop_below_mask_test", Path(__file__).parents[1] / "py" / "VTS_Crop_Below_Mask.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class CropBelowMaskTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.VTS_Crop_Below_Mask()
        self.image = torch.arange(120, dtype=torch.float32).reshape(2, 5, 4, 3) / 255
        self.mask = torch.zeros((2, 5, 4))
        self.mask[0, 1, 0] = 1
        self.mask[1, 2, 3] = 0.01

    def test_global_cut_preserves_pixels_and_width(self):
        result = self.node.crop(self.image, self.mask)[0]
        self.assertTrue(torch.equal(result, self.image[:, 3:, :, :]))
        self.assertEqual(tuple(result.shape), (2, 2, 4, 3))

    def test_empty_and_broadcast(self):
        self.assertTrue(torch.equal(self.node.crop(self.image, torch.zeros(5, 4))[0], self.image))
        self.assertTrue(torch.equal(self.node.crop(self.image, self.mask[:1])[0], self.image[:, 2:, :, :]))

    def test_invalid_masks(self):
        for mask, message in [(torch.ones(1, 5, 4), "bottom row"),
                              (torch.zeros(1, 4, 4), "spatial"),
                              (torch.zeros(3, 5, 4), "batch size"),
                              (torch.zeros(1, 1, 5, 4), "HW or BHW")]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.node.crop(self.image, mask)

    def test_four_input_output_combinations(self):
        with tempfile.TemporaryDirectory() as directory:
            MODULE.save_images(self.image, prefix="source", start_sequence=7,
                               output_dir=directory, format="png", num_workers=1)
            disk = MODULE.DiskImage("source", 7, 2, directory, "png", self.image)
            for source in (self.image, disk):
                for output in ("Tensor", "DiskImage"):
                    with self.subTest(source=type(source).__name__, output=output):
                        result = self.node.crop(source, self.mask, return_type=output, batch_size=1,
                                                prefix="result", start_sequence=23,
                                                output_dir=directory, format="png", num_workers=1)[0]
                        if output == "DiskImage":
                            self.assertEqual((result.prefix, result.start_sequence, result.format),
                                             ("result", 23, "png"))
                            self.assertEqual(tuple(result.shape), (2, 2, 4, 3))
                            result = result.materialize()
                        torch.testing.assert_close(result, self.image[:, 3:, :, :], atol=1 / 255, rtol=0)

    def test_disk_input_mode_uses_configured_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            MODULE.save_images(self.image, prefix="source", start_sequence=7,
                               output_dir=directory, format="png", num_workers=1)
            disk = MODULE.DiskImage("source", 7, 2, directory, "png", self.image)
            result = self.node.crop(disk, self.mask, return_type="Input",
                                    prefix="copy", start_sequence=13,
                                    output_dir=directory, format="png", num_workers=1)[0]
            self.assertEqual((result.prefix, result.start_sequence), ("copy", 13))
            torch.testing.assert_close(result.materialize(), self.image[:, 3:, :, :],
                                       atol=1 / 255, rtol=0)
            self.assertEqual(tuple(disk.materialize().shape), (2, 5, 4, 3))

    def test_disk_metadata_matches_decoded_images(self):
        with tempfile.TemporaryDirectory() as directory:
            for channels, fmt in ((1, "png"), (4, "png"), (4, "jpg"), (4, "webp")):
                image = torch.ones((1, 5, 4, channels), dtype=torch.float64)
                result = self.node.crop(image, torch.zeros(5, 4), return_type="DiskImage",
                                        prefix=f"ch{channels}_{fmt}", output_dir=directory,
                                        format=fmt, num_workers=1)[0]
                decoded = result.materialize()
                self.assertEqual(tuple(result.shape), tuple(decoded.shape))
                self.assertEqual(result.dtype, decoded.dtype)
                self.assertEqual(result.dtype, torch.float32)

    def test_short_disk_read_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            disk = MODULE.DiskImage("source", 7, 2, directory, "png", self.image)
            disk.load_images = lambda **kwargs: self.image[:1]
            with self.assertRaisesRegex(ValueError, "returned 1 frames; expected 2"):
                self.node.crop(disk, self.mask, return_type="Tensor", batch_size=2)

    def test_overlapping_disk_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            disk = MODULE.DiskImage("source", 7, 2, directory, "png", self.image)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                self.node.crop(disk, self.mask, return_type="DiskImage", prefix="source",
                               start_sequence=8, output_dir=directory, format="png")


if __name__ == "__main__":
    unittest.main()

