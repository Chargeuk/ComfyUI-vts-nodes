import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args
args.cpu = True
from comfy.nested_tensor import NestedTensor
import nodes

NODE_PATH = Path(__file__).parents[1] / "py" / "VTS_VAEDecodeFastH3.py"
SPEC = importlib.util.spec_from_file_location("vts_fast_h3_decode_test", NODE_PATH)
NODE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NODE)
from vts_disk_latent import save_latent
from vtsUtils import DiskImage


class FastH3DecodeTests(unittest.TestCase):
    def setUp(self):
        self.video = torch.arange(96, dtype=torch.float32).reshape(1, 24, 2, 1, 2)
        self.audio = torch.arange(64, dtype=torch.float32).reshape(1, 32, 2, 1)
        self.samples = {"samples": NestedTensor((self.video, self.audio)), "tag": "preserved"}
        self.images = torch.rand(3, 8, 9, 3, generator=torch.Generator().manual_seed(31))
        self.calls = []
        owner = self

        class Decoder:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"samples": ("LATENT",), "vae_name": (["fast"],),
                                     "keep_loaded": ("BOOLEAN", {"default": False})},
                        "optional": {"vae": ("VAE",)}}

            def decode(self, samples, vae_name, keep_loaded, vae=None):
                owner.calls.append((samples, vae_name, keep_loaded, vae))
                if vae is not None:
                    return vae.decode(samples)
                return (owner.images.clone(),)

        self.decoder = Decoder
        self.registration = patch.dict(nodes.NODE_CLASS_MAPPINGS, {"OpenH3RegenFastVAEDecode": Decoder})
        self.registration.start()
        self.addCleanup(self.registration.stop)
        self.node = NODE.VTS_VAEDecodeFastH3()

    def test_four_storage_combinations_round_trip_nested_av(self):
        for disk_input in (False, True):
            for disk_output in (False, True):
                with self.subTest(disk_input=disk_input, disk_output=disk_output), tempfile.TemporaryDirectory() as directory:
                    samples = save_latent(self.samples, output_dir=directory) if disk_input else self.samples
                    result, = self.node.decode(samples, "fast", True,
                        latent_device_policy="CPU", return_type="DiskImage" if disk_output else "Tensor",
                        output_dir=directory, prefix="decoded", start_sequence=7, format="png",
                        num_workers=1, compression_level=3, quality=95)
                    received, name, keep, vae = self.calls[-1]
                    video, audio = received["samples"].unbind()
                    torch.testing.assert_close(video, self.video, rtol=0, atol=0)
                    torch.testing.assert_close(audio, self.audio, rtol=0, atol=0)
                    self.assertEqual(video.device.type, "cpu")
                    self.assertEqual(received["tag"], "preserved")
                    self.assertEqual((name, keep, vae), ("fast", True, None))
                    if disk_input:
                        self.assertTrue(list(Path(directory).glob("*.disklatent")))
                    if disk_output:
                        self.assertIsInstance(result, DiskImage)
                        self.assertEqual([p.name for p in sorted(Path(directory).glob("decoded_*.png"))],
                                         ["decoded_%06d.png" % i for i in range(7, 10)])
                        torch.testing.assert_close(result.materialize(), self.images, atol=1/255, rtol=0)
                    else:
                        torch.testing.assert_close(result, self.images, rtol=0, atol=0)

    def test_schema_and_forwarded_fallback(self):
        schema = self.node.INPUT_TYPES()
        upstream = self.decoder.INPUT_TYPES()
        for group in ("required", "optional"):
            for name, spec in upstream[group].items():
                self.assertEqual(schema[group][name], spec)
        self.assertEqual(schema["required"]["return_type"][1]["default"], "Tensor")
        class Fallback:
            def decode(inner, samples):
                self.assertIs(samples, self.samples)
                return (self.images * 0.5,)
        fallback = Fallback()
        result, = self.node.decode(self.samples, "fast", False, vae=fallback)
        self.assertIs(self.calls[-1][-1], fallback)
        torch.testing.assert_close(result, self.images * 0.5, rtol=0, atol=0)

    def test_missing_dependency_is_actionable_and_schema_still_available(self):
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, {}, clear=True):
            self.assertIn("vae_name", self.node.INPUT_TYPES()["required"])
            with self.assertRaisesRegex(RuntimeError, "ComfyUI-Open-H3-Regenerate"):
                self.node.decode(self.samples, "fast", False)


if __name__ == "__main__":
    unittest.main()
