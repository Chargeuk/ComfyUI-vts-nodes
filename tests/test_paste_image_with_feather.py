import importlib.util
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location("vts_paste_test", Path(__file__).parents[1] / "py" / "VTS_Paste_Image_With_Feather.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class PasteImageTests(unittest.TestCase):
    def setUp(self):
        self.node = MODULE.VTS_Paste_Image_With_Feather()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def disk(self, tensor, prefix):
        MODULE.save_images(tensor, prefix=prefix, start_sequence=2, output_dir=self.temp.name, format="png", num_workers=1)
        return MODULE.DiskImage(prefix, 2, len(tensor), self.temp.name, "png", tensor)

    def test_geometry_and_clipping(self):
        dest = torch.zeros(1, 6, 8, 3)
        src = torch.ones(1, 2, 4, 3)
        width = self.node.paste(dest, src, match_axis="width", left=2, top=1)[0]
        expected = dest.clone()
        expected[:, 1:5, 2:8] = 1
        torch.testing.assert_close(width, expected)
        height = self.node.paste(dest, src, match_axis="height", left=-3, top=-2)[0]
        expected = dest.clone()
        expected[:, :4, :8] = 1
        torch.testing.assert_close(height, expected)
        torch.testing.assert_close(self.node.paste(dest, src, left=-100)[0], dest)
        torch.testing.assert_close(dest, torch.zeros_like(dest))
        torch.testing.assert_close(src, torch.ones_like(src))

    def test_independent_feathers_and_clipped_coordinates(self):
        dest = torch.zeros(1, 5, 5, 3)
        src = torch.ones_like(dest)
        result = self.node.paste(dest, src, feather_left=2, feather_right=1, feather_top=2, feather_bottom=1)[0]
        x = torch.tensor([0., .5, 1., 1., 0.])
        y = torch.tensor([0., .5, 1., 1., 0.])
        torch.testing.assert_close(result[0, :, :, 0], y[:, None] * x[None, :])
        clipped = self.node.paste(dest, src, left=-1, top=-1, feather_left=2, feather_top=2)[0]
        self.assertEqual(clipped[0, 0, 0, 0].item(), .25)

    def test_alpha_and_dtype(self):
        dest = torch.tensor([[[[0., 0., 1., .5]]]], dtype=torch.float64)
        src = torch.tensor([[[[1., 0., 0., .5]]]])
        result = self.node.paste(dest, src)[0]
        torch.testing.assert_close(result, torch.tensor([[[[2/3, 0., 1/3, .75]]]], dtype=torch.float64))
        self.assertEqual(dest[0, 0, 0, 3].item(), .5)
        src[..., 3] = 0
        torch.testing.assert_close(self.node.paste(dest, src)[0], dest)

    def test_half_precision_ramp_and_disk_output(self):
        dest = torch.zeros(2, 1, 4096, 3, dtype=torch.bfloat16)
        overlay = torch.ones(1, 1, 4096, 3, dtype=torch.bfloat16)
        result = self.node.paste(dest, overlay, feather_left=4095)[0]
        self.assertEqual(result.dtype, torch.bfloat16)
        self.assertGreater(result[0, 0, 2049, 0].item(), result[0, 0, 2040, 0].item())
        original_save = MODULE.save_images
        with patch.object(MODULE, "save_images", wraps=original_save) as save:
            disk = self.node.paste(dest, overlay, return_type="DiskImage", prefix="half",
                                   output_dir=self.temp.name, format="png", num_workers=1)[0]
            self.assertEqual(save.call_count, 2)
            self.assertTrue(all(call.args[0].shape[0] == 1 for call in save.call_args_list))
        self.assertEqual(disk.materialize().shape[0], 2)

    def test_resizing_transparency_has_no_color_halo(self):
        dest = torch.zeros(1, 1, 4, 3)
        overlay = torch.tensor([[[[1., 0., 0., 1.], [0., 0., 1., 0.]]]])
        result = self.node.paste(dest, overlay)[0]
        self.assertTrue(torch.all(result[..., 2] == 0))
        self.assertGreater(result[0, 0, 1, 0].item(), 0)

    def test_mixed_inputs_outputs_cycle_and_overlap(self):
        dest = torch.zeros(3, 2, 2, 3)
        overlay = torch.stack([torch.ones(2, 2, 3), torch.zeros(2, 2, 3)])
        dd, od = self.disk(dest, "dest"), self.disk(overlay, "overlay")
        for d, s in ((dest, od), (dd, overlay)):
            expected = self.node.paste(d, s)[0]
            torch.testing.assert_close(expected[:, 0, 0, 0], torch.tensor([1., 0., 1.]))
            result = self.node.paste(d, s, return_type="DiskImage", prefix="result", start_sequence=8,
                                     output_dir=self.temp.name, format="png", num_workers=1)[0]
            actual = result.materialize()
            torch.testing.assert_close(actual, expected, atol=1/255, rtol=0)
            self.assertEqual(result.shape, tuple(actual.shape))
            self.assertEqual(result.dtype, actual.dtype)
        for d, s, prefix in ((dd, overlay, "dest"), (dest, od, "overlay")):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                self.node.paste(d, s, return_type="DiskImage", prefix=prefix, start_sequence=2,
                                output_dir=self.temp.name, format="png")
        self.assertEqual(self.node.INPUT_TYPES()["required"]["return_type"][1]["default"], "Tensor")


if __name__ == "__main__":
    unittest.main()
