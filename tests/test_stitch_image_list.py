import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location(
    "vts_stitch_list_test", Path(__file__).parents[1] / "py" / "VTS_Stitch_Image_List.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class StitchImageListTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.VTS_Stitch_Image_List()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.red = torch.tensor([1., 0., 0.]).expand(1, 2, 2, 3).clone()
        self.blue = torch.tensor([0., 0., 1.]).expand(1, 1, 2, 3).clone()
        MODULE.save_images(self.blue, prefix="source", start_sequence=7,
                           output_dir=self.temp.name, format="png", num_workers=1)
        self.disk = MODULE.DiskImage("source", 7, 1, self.temp.name, "png", self.blue)

    def test_all_directions_and_layouts(self):
        # Both axes differ, so each orientation exercises scaling and padding.
        red = torch.tensor([1., 0., 0.])
        blue = torch.tensor([0., 0., 1.])
        green = torch.tensor([0., 1., 0.])
        first = red.expand(1, 4, 6, 3).clone()
        second = blue.expand(1, 2, 2, 3).clone()
        MODULE.save_images(second, prefix="matrix", start_sequence=0,
                           output_dir=self.temp.name, format="png", num_workers=1)
        disk = MODULE.DiskImage("matrix", 0, 1, self.temp.name, "png", second)
        for direction in ("right", "left", "down", "up"):
            for layout in ("Scale", "Pad"):
                with self.subTest(direction=direction, layout=layout):
                    result = self.node.stitch([first, disk], [direction], [layout], [1], ["green"])[0][0]
                    horizontal = direction in ("left", "right")
                    reverse = direction in ("left", "up")
                    if horizontal:
                        blue_width = 4 if layout == "Scale" else 2
                        expected = torch.zeros((4, 6 + 2 + blue_width, 3))
                        red_x = blue_width + 2 if reverse else 0
                        blue_x = 0 if reverse else 8
                        gap_x = blue_width if reverse else 6
                        expected[:, red_x:red_x + 6] = red
                        y = 0 if layout == "Scale" else 1
                        height = 4 if layout == "Scale" else 2
                        expected[y:y + height, blue_x:blue_x + blue_width] = blue
                        expected[:, gap_x:gap_x + 2] = green
                    else:
                        blue_height = 6 if layout == "Scale" else 2
                        expected = torch.zeros((4 + 2 + blue_height, 6, 3))
                        red_y = blue_height + 2 if reverse else 0
                        blue_y = 0 if reverse else 6
                        gap_y = blue_height if reverse else 4
                        expected[red_y:red_y + 4] = red
                        x = 0 if layout == "Scale" else 2
                        width = 6 if layout == "Scale" else 2
                        expected[blue_y:blue_y + blue_height, x:x + width] = blue
                        expected[gap_y:gap_y + 2] = green
                    torch.testing.assert_close(result, expected, atol=1e-6, rtol=0)

    def test_direction_independent_dtype_and_gray_conversion(self):
        gray = torch.full((1, 1, 1, 1), 0.25, dtype=torch.float64)
        for direction in ("right", "left", "down", "up"):
            with self.subTest(direction=direction):
                result = self.node.stitch([gray, self.red], direction=direction, layout="Pad")[0]
                self.assertEqual(result.dtype, torch.float64)
                if direction in ("right", "down"):
                    pixel = result[0, 0, 0]
                elif direction == "left":
                    pixel = result[0, 0, -1]
                else:
                    pixel = result[0, -1, 0]
                torch.testing.assert_close(pixel, torch.full((3,), 0.25, dtype=torch.float64))
        if torch.cuda.is_available():
            gpu = self.red.cuda()
            for direction in ("right", "left"):
                self.assertEqual(self.node.stitch([gpu, self.disk], direction=direction)[0].device, gpu.device)

    def test_batch_flatten_single_and_empty(self):
        batch = torch.cat([self.red, self.red * 0.5], dim=0)
        result = self.node.stitch([batch, self.disk], layout="Pad", spacing_color="black")[0]
        self.assertEqual(tuple(result.shape), (1, 2, 6, 3))
        torch.testing.assert_close(result[:, :, :2], batch[:1])
        torch.testing.assert_close(result[:, :, 2:4], batch[1:])
        torch.testing.assert_close(result[:, :1, 4:], self.blue)
        torch.testing.assert_close(self.node.stitch(self.red)[0], self.red)
        with self.assertRaisesRegex(ValueError, "empty"):
            self.node.stitch([])

    def test_output_defaults_disk_round_trip_and_overlap(self):
        defaults = self.node.INPUT_TYPES()["required"]
        self.assertTrue(self.node.INPUT_IS_LIST)
        self.assertEqual(defaults["return_type"][1]["default"], "Tensor")
        self.assertIsInstance(self.node.stitch([self.disk])[0], torch.Tensor)
        result = self.node.stitch([self.red, self.disk], layout="Pad", return_type=["DiskImage"],
                                  prefix=["result"], start_sequence=[12], output_dir=[self.temp.name],
                                  format=["png"], num_workers=[1])[0]
        decoded = result.materialize()
        expected = self.node.stitch([self.red, self.disk], layout="Pad")[0]
        torch.testing.assert_close(decoded, expected, atol=1 / 255, rtol=0)
        self.assertEqual(tuple(result.shape), tuple(decoded.shape))
        self.assertEqual(result.dtype, decoded.dtype)
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.node.stitch([self.red, self.disk], return_type="DiskImage", prefix="source",
                             start_sequence=7, output_dir=self.temp.name, format="png")
        torch.testing.assert_close(self.disk.materialize(), self.blue)

    def test_channel_conversion_metadata_and_padding(self):
        rgba = torch.ones((1, 1, 1, 4), dtype=torch.float64)
        for fmt in ("png", "jpg", "webp"):
            with self.subTest(fmt=fmt):
                result = self.node.stitch([rgba], return_type="DiskImage", prefix="rgba_" + fmt,
                                          output_dir=self.temp.name, format=fmt, num_workers=1)[0]
                decoded = result.materialize()
                self.assertEqual(tuple(result.shape), tuple(decoded.shape))
                self.assertEqual(result.dtype, decoded.dtype)
        one = torch.ones((1, 1, 1, 1))
        result = self.node.stitch([one, self.red], layout="Pad", spacing_width=1,
                                  spacing_color="white")[0]
        self.assertEqual(tuple(result.shape), (1, 2, 5, 3))
        self.assertTrue(torch.all(result[0, 0, 0] == 1))
        self.assertTrue(torch.all(result[0, 1, 0] == 1))


if __name__ == "__main__":
    unittest.main()
