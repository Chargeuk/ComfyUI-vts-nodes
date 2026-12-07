"""CPU regressions for lazy AUDIO across shared VTS entry points."""
from collections.abc import Mapping
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from comfy.cli_args import args
args.cpu = True

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "vtsUtils"))
import VTS_DiskAudio as audio_nodes
import VTS_Generated_Wrappers as wrappers
import VTS_MiniMaxH3MotionContext as motion
from vts_disk_audio import DiskAudio, materialize_audio, save_audio


class LazyAudio(Mapping):
    def __init__(self, data, disk=None):
        self.data = data
        self.disk = disk
        self.loads = 0
        self.loaded = False

    def __getitem__(self, key):
        if not self.loaded:
            self.loaded = True
            self.loads += 1
        return self.data[key]

    def __iter__(self):
        return iter(self.data)

    def __len__(self):
        return len(self.data)


class FileLazyAudio(LazyAudio):
    def to_disk_audio(self):
        self.conversions = getattr(self, "conversions", 0) + 1
        return self.disk


class Unrelated(Mapping):
    def __getitem__(self, key):
        if key == "value":
            return 12
        raise KeyError(key)

    def __iter__(self):
        return iter(("value",))

    def __len__(self):
        return 1


class LazyAudioIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.audio = {"waveform": torch.ones(1, 2, 1000), "sample_rate": 32000, "label": "preserved"}
        self.disk = save_audio(self.audio, output_dir=self.temp.name, format="Exact")

    def representations(self):
        return (self.audio, self.disk, LazyAudio(self.audio))

    def test_materialize_audio_node_and_nested_memo(self):
        for audio in self.representations():
            with self.subTest(audio=type(audio).__name__):
                result, = audio_nodes.VTSMaterializeAudio().load(
                    audio, audio_device_policy="Specified", audio_device="cpu")
                self.assertIsInstance(result, dict)
                self.assertEqual(result["label"], "preserved")
                self.assertTrue(torch.equal(result["waveform"], self.audio["waveform"]))
                if audio is self.audio:
                    self.assertIs(result, audio)
                if isinstance(audio, LazyAudio):
                    self.assertIs(result["waveform"], audio.data["waveform"])
                    self.assertEqual(audio.loads, 1)
        lazy = LazyAudio(self.audio)
        unrelated = Unrelated()
        result = materialize_audio({"items": [lazy, lazy, unrelated]}, "CPU")
        self.assertIs(result["items"][0], result["items"][1])
        self.assertIs(result["items"][2], unrelated)

    def test_generated_wrapper_gets_native_dict(self):
        class StrictUpstream:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"audio": ("AUDIO",)}}

            RETURN_TYPES = ("INT",)
            FUNCTION = "run"
            CATEGORY = "audio"

            def run(self, audio):
                if not isinstance(audio, dict):
                    raise TypeError("strict upstream requires a dict")
                return (audio["waveform"].shape[-1],)

        spec = wrappers._build_legacy_wrapper_spec("StrictUpstream", StrictUpstream, {})
        wrapper, _ = wrappers._create_wrapper_class(spec)
        for audio in self.representations():
            with self.subTest(audio=type(audio).__name__):
                self.assertEqual(wrapper().execute(audio=audio, vts_audio_device_policy="CPU"), (1000,))

    def test_motion_context_direct_audio_tail(self):
        class AudioVAE:
            audio_sample_rate = 32000

            def encode(self, waveform):
                self.waveform = waveform
                return torch.zeros(1, 32, 2, 3)

        for audio in self.representations():
            with self.subTest(audio=type(audio).__name__):
                vae = AudioVAE()
                latent, count, _ = motion._encoded_audio_tail(vae, audio, 22)
                self.assertEqual(count, 3)
                self.assertEqual(tuple(latent.shape), (1, 32, 2, 3))
                self.assertEqual(tuple(vae.waveform.shape), (1, 1000, 2))

    def test_audio_to_disk_keeps_lazy_file_shortcut_under_device_policies(self):
        for policy in ("Original", "CPU", "Specified"):
            with self.subTest(policy=policy):
                lazy = FileLazyAudio(self.audio, self.disk)
                result, = audio_nodes.VTSAudioToDisk().save(
                    lazy, audio_format="Exact", audio_output_dir=self.temp.name,
                    audio_device_policy=policy, audio_device="cpu")
                self.assertIsInstance(result, DiskAudio)
                self.assertTrue(torch.equal(result.materialize()["waveform"], self.audio["waveform"]))
                self.assertEqual(lazy.conversions, 1)
                self.assertEqual(lazy.loads, 0)

    def test_keep_disk_inputs_remains_lazy(self):
        from vts_audio_nodes import disk_audio_node

        class Shortcut:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {"audio": ("AUDIO",)}}

            RETURN_TYPES = ("AUDIO",)
            FUNCTION = "run"

            def run(self, audio):
                return (audio,)

        disk_audio_node(Shortcut, keep_disk_inputs=("audio",))
        lazy = LazyAudio(self.audio)
        result, = Shortcut().run(lazy)
        self.assertIs(result, lazy)
        self.assertEqual(lazy.loads, 0)


if __name__ == "__main__":
    unittest.main()
