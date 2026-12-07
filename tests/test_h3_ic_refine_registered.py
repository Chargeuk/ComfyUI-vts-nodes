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
    def test_adjustable_schedule_registered_wiring_and_legacy_defaults(self):
        class RegisteredNode(node.NODE_CLASS_MAPPINGS["VTSMiniMaxH3ICRefine"]):
            pass
        disk_audio_node(RegisteredNode, prefix="VTSMiniMaxH3ICRefine")
        optional = RegisteredNode.INPUT_TYPES()["optional"]
        self.assertEqual(list(optional)[-2:], ["refinement_steps", "refinement_start"])
        self.assertLess(list(optional).index("audio_device"), list(optional).index("refinement_steps"))
        self.assertLess(list(optional).index("refined_latent_compression_level"), list(optional).index("refinement_steps"))
        schedule, config = optional["refinement_sigma_schedule"]
        self.assertEqual(schedule, node._SCHEDULE + [node._ADJUSTABLE_SCHEDULE])
        self.assertEqual(config["default"], node._ADJUSTABLE_SCHEDULE)
        self.assertEqual(optional["refinement_steps"][1]["default"], 3)
        self.assertNotIn("max", optional["refinement_steps"][1])
        self.assertEqual(optional["refinement_start"][1]["default"], 1.0)
        captured = []
        def refine(*args, **kwargs):
            captured.append(args[11])
            return args[2]
        common = dict(model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=AudioVAE(),
                      images=torch.ones(5, 32, 32, 3),
                      audio={"waveform": torch.ones(1, 2, 100), "sample_rate": 32000},
                      audio_mode="Input Audio")
        preset = torch.tensor([0.75, 0.0])
        with (mock.patch.object(node, "prepare_ic_options", return_value=(preset, "", "", "", "")) as prepare,
              mock.patch.object(node, "refine", side_effect=refine)):
            RegisteredNode().execute(**common, refinement_sigma_schedule=node._ADJUSTABLE_SCHEDULE,
                                     refinement_steps=4, refinement_start=0.0)
            self.assertTrue(torch.equal(captured[-1], node.adjustable_sigmas(4, 0)))
            RegisteredNode().execute(**common)
            self.assertIs(captured[-1], preset)
            self.assertEqual(prepare.call_args.args[0], node._SCHEDULE[0])
            custom = torch.tensor([0.8, 0.4, 0])
            RegisteredNode().execute(**common, refinement_sigma_schedule=node._SCHEDULE[2],
                                     refine_sigmas=custom, refinement_steps=0, refinement_start=-1)
            self.assertIs(prepare.call_args.args[1], custom)
            self.assertIs(captured[-1], preset)

    def test_registered_audio_wrapper_all_output_combinations(self):
        # This is the same registration call made for every class by __init__.py.
        class RegisteredNode(node.NODE_CLASS_MAPPINGS["VTSMiniMaxH3ICRefine"]):
            pass

        cls = RegisteredNode
        disk_audio_node(cls, prefix="VTSMiniMaxH3ICRefine")
        self.assertEqual(cls.VTS_DISK_AUDIO_SUPPORT["inputs"], ["audio"])
        seen = []
        def refine(*args, **kwargs):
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
                        original, refined, frame_count = cls().execute(
                            model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=AudioVAE(),
                            images=torch.ones(5, 32, 32, 3), audio=audio, mode="Refine",
                            audio_mode="Input Audio", latent_return_type=first, latent_output_dir=directory,
                            latent_prefix="original_case", refined_latent_return_type=second,
                            refined_latent_output_dir=directory, refined_latent_prefix="refined_case",
                            latent_device_policy="Specified", latent_device="cpu",
                            audio_device_policy="CPU")
                        self.assertEqual(frame_count, 5)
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
            mock.patch.object(node, "refine", side_effect=lambda *args, **kwargs: args[2]),
        ):
            original, refined, frame_count = RegisteredNode().execute(
                model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=audio_vae,
                images=torch.ones(5, 32, 32, 3), audio=audio, mode="Refine",
                audio_mode="Input Audio", latent_return_type="Tensor",
                refined_latent_return_type="Tensor")
            self.assertEqual(frame_count, 5)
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


    def test_padding_preserves_frames_and_soundtrack(self):
        class RegisteredNode(node.NODE_CLASS_MAPPINGS["VTSMiniMaxH3ICRefine"]):
            pass

        class InspectVideoVAE:
            def encode(self, frames):
                self.frames = frames.clone()
                latent_t = node.temporal_shape(frames.shape[0])[1]
                return torch.full((1, 24, latent_t, 2, 2), 2.0)

        class InspectAudioVAE(AudioVAE):
            def encode(self, waveform):
                self.waveform = waveform.clone()
                return super().encode(waveform)

        disk_audio_node(RegisteredNode, prefix="VTSMiniMaxH3ICRefine")
        wave = torch.arange(200, dtype=torch.float32).reshape(1, 2, 100)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(node, "prepare_ic_options",
                              return_value=(torch.tensor([0.5, 0]), "", "", "", "")),
            mock.patch.object(node, "refine", side_effect=lambda *args, **kwargs: args[2]),
            mock.patch.object(node.MiniMaxH3LatentUpscaleWithModel, "execute",
                              side_effect=lambda model, target, width, height: (target,)),
        ):
            for count, aligned in ((1, 5), (5, 5), (6, 22), (247, 260)):
                for mode in ("Refine", "Upscale & Refine"):
                    with self.subTest(count=count, mode=mode):
                        frames = torch.arange(count, dtype=torch.float32).reshape(count, 1, 1, 1).expand(-1, 32, 32, 3).clone()
                        video_vae, audio_vae = InspectVideoVAE(), InspectAudioVAE()
                        original, refined, frame_count = RegisteredNode().execute(
                            model=object(), clip=object(), video_vae=video_vae, audio_vae=audio_vae,
                            images=frames, audio={"waveform": wave, "sample_rate": 32000},
                            mode=mode, audio_mode="Input Audio", upscale_model=object(),
                            latent_return_type="DiskLatent", latent_output_dir=directory,
                            refined_latent_return_type="Tensor")
                        self.assertEqual(frame_count, count)
                        self.assertEqual(video_vae.frames.shape[0], aligned)
                        self.assertTrue(torch.equal(video_vae.frames[:count], frames))
                        if count < aligned:
                            self.assertTrue(torch.equal(video_vae.frames[count:],
                                frames[-1:].expand(aligned - count, -1, -1, -1)))
                        self.assertTrue(torch.equal(audio_vae.waveform, wave.movedim(1, -1)))
                        self.assertTrue(torch.equal(original.materialize()["samples"].tensors[1],
                                                    refined["samples"].tensors[1]))

    def test_padded_disk_image_uses_bounded_reads(self):
        class RegisteredNode(node.NODE_CLASS_MAPPINGS["VTSMiniMaxH3ICRefine"]):
            pass

        class InspectVideoVAE:
            def encode(self, frames):
                self.frames = frames.clone()
                return torch.zeros(1, 24, 7, 2, 2)

        disk_audio_node(RegisteredNode, prefix="VTSMiniMaxH3ICRefine")
        frames = torch.arange(6, dtype=torch.float32).reshape(6, 1, 1, 1).expand(-1, 32, 32, 3).clone()
        disk = node.DiskImage("frames", 0, 6, "unused", "png", frames)
        reads = []
        def materialize(start=0, count=None):
            reads.append((start, count))
            return frames[start:start + count]
        vae = InspectVideoVAE()
        with (
            mock.patch.object(disk, "materialize", side_effect=materialize),
            mock.patch.object(node, "prepare_ic_options",
                              return_value=(torch.tensor([0.5, 0]), "", "", "", "")),
            mock.patch.object(node, "refine", side_effect=lambda *args, **kwargs: args[2]),
        ):
            _, _, count = RegisteredNode().execute(
                model=object(), clip=object(), video_vae=vae, audio_vae=AudioVAE(),
                images=disk, audio={"waveform": torch.ones(1, 2, 100), "sample_rate": 32000},
                mode="Refine", audio_mode="Input Audio")
        self.assertEqual(count, 6)
        self.assertEqual(reads, [(0, 1), (1, 5)])
        self.assertTrue(torch.equal(vae.frames[:6], frames))
        self.assertTrue(torch.equal(vae.frames[6:], frames[-1:].expand(16, -1, -1, -1)))


if __name__ == "__main__":
    unittest.main()
