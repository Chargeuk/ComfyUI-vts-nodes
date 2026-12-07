"""Registered H3 IC AUDIO/DiskLatent integration, using CPU-only fakes."""
from collections.abc import Mapping
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from comfy.cli_args import args
args.cpu = True
from comfy.nested_tensor import NestedTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "vtsUtils"))
import VTS_H3ICRefine as node
from vts_audio_nodes import disk_audio_node
from vts_disk_audio import save_audio
from vts_disk_latent import DiskLatent


class VideoVAE:
    def encode(self, frames):
        return torch.full((1, 24, 2, 2, 2), 2.0)


class AudioVAE:
    audio_sample_rate = 32000

    def encode(self, wave):
        return torch.full((1, 32, 2, 9), 3.0)


class RegisteredICRefineTests(unittest.TestCase):
    def test_registered_audio_wrapper_all_output_combinations(self):
        # This is the same registration call made for every class by __init__.py.
        class RegisteredNode(node.NODE_CLASS_MAPPINGS["VTSMiniMaxH3ICRefine"]):
            pass

        cls = RegisteredNode
        disk_audio_node(cls, prefix="VTSMiniMaxH3ICRefine")
        self.assertEqual(cls.VTS_DISK_AUDIO_SUPPORT["inputs"], ["audio"])
        seen = []
        def refine(*args):
            seen.append(args[-1])
            target_video = args[2]["samples"].tensors[0]
            target_video.add_(7)
            return {"samples": NestedTensor((target_video, args[1]["samples"].tensors[1]))}
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(node, "prepare_ic_options",
                              return_value=(torch.tensor([0.5, 0]), "", "", "", "")),
            mock.patch.object(node, "refine", side_effect=refine),
        ):
            audio = {"waveform": torch.ones(1, 2, 100), "sample_rate": 32000}
            audio = save_audio(audio, output_dir=directory, format="Exact")
            for first in ("Tensor", "DiskLatent"):
                for second in ("Tensor", "DiskLatent"):
                    with self.subTest(original=first, refined=second):
                        original, refined = cls().execute(
                            model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=AudioVAE(),
                            images=torch.ones(5, 32, 32, 3), audio=audio, mode="Refine",
                            audio_mode="Input Audio", latent_return_type=first, latent_output_dir=directory,
                            latent_prefix="original_case", refined_latent_return_type=second,
                            refined_latent_output_dir=directory, refined_latent_prefix="refined_case",
                            latent_device_policy="Specified", latent_device="cpu",
                            audio_device_policy="CPU")
                        self.assertEqual(isinstance(original, DiskLatent), first == "DiskLatent")
                        self.assertEqual(isinstance(refined, DiskLatent), second == "DiskLatent")
                        if isinstance(original, DiskLatent):
                            self.assertTrue(Path(original.path).name.startswith("original_case"))
                            original = original.materialize()
                        if isinstance(refined, DiskLatent):
                            self.assertTrue(Path(refined.path).name.startswith("refined_case"))
                            refined = refined.materialize()
                        self.assertTrue(torch.all(original["samples"].tensors[0] == 2))
                        self.assertTrue(torch.all(refined["samples"].tensors[0] == 9))
                        self.assertTrue(torch.equal(original["samples"].tensors[1], refined["samples"].tensors[1]))
            self.assertEqual(seen, [node.AUDIO_MODES[1]] * 4)


    def test_registered_lazy_audio_mapping(self):
        class RegisteredNode(node.NODE_CLASS_MAPPINGS["VTSMiniMaxH3ICRefine"]):
            pass

        class LazyAudio(Mapping):
            def __init__(self, values):
                self.values = values
                self.loaded = None
                self.loads = 0

            def __getitem__(self, key):
                if self.loaded is None:
                    self.loaded = self.values
                    self.loads += 1
                return self.loaded[key]

            def __iter__(self):
                return iter(self.values)

            def __len__(self):
                return len(self.values)

        disk_audio_node(RegisteredNode, prefix="VTSMiniMaxH3ICRefine")
        waveform = torch.arange(200, dtype=torch.float32).reshape(1, 2, 100)
        audio = LazyAudio({"waveform": waveform, "sample_rate": 32000})
        audio_vae = AudioVAE()
        with (
            mock.patch.object(node, "prepare_ic_options",
                              return_value=(torch.tensor([0.5, 0]), "", "", "", "")),
            mock.patch.object(audio_vae, "encode", wraps=audio_vae.encode) as encode,
            mock.patch.object(node, "refine", side_effect=lambda *args: args[2]),
        ):
            original, refined = RegisteredNode().execute(
                model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=audio_vae,
                images=torch.ones(5, 32, 32, 3), audio=audio, mode="Refine",
                audio_mode="Input Audio", latent_return_type="Tensor",
                refined_latent_return_type="Tensor")
            self.assertEqual(audio.loads, 1)
            self.assertTrue(torch.equal(encode.call_args.args[0], waveform.movedim(1, -1)))
            self.assertTrue(torch.equal(original["samples"].tensors[1], refined["samples"].tensors[1]))

            for invalid, message in (
                (LazyAudio({"sample_rate": 32000}), "waveform tensor"),
                (LazyAudio({"waveform": waveform}), "sample_rate"),
            ):
                with self.subTest(invalid=message), self.assertRaisesRegex(ValueError, message):
                    RegisteredNode().execute(
                        model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=audio_vae,
                        images=torch.ones(5, 32, 32, 3), audio=invalid, mode="Refine",
                        audio_mode="Input Audio")


if __name__ == "__main__":
    unittest.main()
