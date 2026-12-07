"""CPU-only contract tests for the H3 source video IC node."""
import sys
from pathlib import Path

import pytest
import torch
from comfy.cli_args import args
args.cpu = True
from comfy.nested_tensor import NestedTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "vtsUtils"))
import VTS_H3ICRefine as node
from vts_disk_latent import DiskLatent


class VideoVAE:
    def __init__(self):
        self.frames = None

    def encode(self, frames):
        self.frames = frames.clone()
        return torch.full((1, 24, 2, 2, 2), 2.0)


class AudioVAE:
    audio_sample_rate = 32000

    def __init__(self):
        self.waveform = None

    def encode(self, waveform):
        self.waveform = waveform.clone()
        return torch.full((1, 32, 2, 9), 3.0)


def inputs():
    return dict(model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=AudioVAE(),
                images=torch.ones(5, 32, 32, 3),
                audio={"waveform": torch.ones(1, 2, 100), "sample_rate": 32000},
                mode="Refine", audio_mode="Input Audio", refine_seed=42, refine_prompt="detail")


def patch_pipeline(monkeypatch):
    seen = []
    monkeypatch.setattr(node, "prepare_ic_options",
                        lambda *a: (torch.tensor([0.5, 0.0]), "silence", "source", "cache", "basis"))
    def fake_refine(*a):
        seen.append(a)
        a[2]["samples"].tensors[0].add_(7)
        return {"samples": NestedTensor((a[2]["samples"].tensors[0], a[1]["samples"].tensors[1]))}
    monkeypatch.setattr(node, "refine", fake_refine)
    return seen


@pytest.mark.parametrize("mode,audio_mode,expected", [
    ("Refine", "Input Audio", node.AUDIO_MODES[1]),
    ("Upscale & Refine", "Silence", node.AUDIO_MODES[0]),
])
def test_modes_preserve_inputs_and_original(monkeypatch, mode, audio_mode, expected):
    seen = patch_pipeline(monkeypatch)
    upscaled = []
    def upscale(model, target, width, height):
        upscaled.append((model, width, height))
        return (target,)
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", upscale)
    data = inputs()
    data.update(mode=mode, audio_mode=audio_mode, upscale_model="upscaler", upscale_width=64, upscale_height=32)
    original, refined = node.VTSMiniMaxH3ICRefine().execute(**data)
    assert len(seen) == 1
    assert len(upscaled) == (mode == "Upscale & Refine")
    assert seen[0][12:14] == (42, "detail")
    assert seen[0][-1] == expected
    assert torch.all(original["samples"].tensors[0] == 2)
    assert torch.all(refined["samples"].tensors[0] == 9)
    assert torch.equal(original["samples"].tensors[1], refined["samples"].tensors[1])
    assert torch.all(data["images"] == 1) and torch.all(data["audio"]["waveform"] == 1)
    assert data["audio_vae"].waveform.shape == (1, 100, 2)


@pytest.mark.parametrize("first,second", [("DiskLatent", "Tensor"), ("Tensor", "DiskLatent")])
def test_independent_disk_outputs(monkeypatch, tmp_path, first, second):
    patch_pipeline(monkeypatch)
    original, refined = node.VTSMiniMaxH3ICRefine().execute(
        **inputs(), latent_return_type=first, latent_output_dir=str(tmp_path),
        refined_latent_return_type=second, refined_latent_output_dir=str(tmp_path))
    assert isinstance(original, DiskLatent) == (first == "DiskLatent")
    assert isinstance(refined, DiskLatent) == (second == "DiskLatent")


def test_rejects_unrepresentable_frames_and_spatial_crop(monkeypatch):
    patch_pipeline(monkeypatch)
    data = inputs()
    data["images"] = torch.zeros(6, 32, 32, 3)
    with pytest.raises(ValueError, match=r"5 \+ 17k"):
        node.VTSMiniMaxH3ICRefine().execute(**data)
    data["images"] = torch.zeros(5, 33, 32, 3)
    with pytest.raises(ValueError, match="multiples of 32"):
        node.VTSMiniMaxH3ICRefine().execute(**data)


def test_disk_image_and_audio_inputs(monkeypatch, tmp_path):
    from vts_disk_audio import save_audio
    patch_pipeline(monkeypatch)
    data = inputs()
    frames = data["images"]
    disk_images = node.DiskImage("frames", 0, 5, str(tmp_path), "png", frames)
    monkeypatch.setattr(node.DiskImage, "materialize", lambda self: frames)
    data["images"] = disk_images
    data["audio"] = save_audio(data["audio"], output_dir=str(tmp_path), format="Exact")
    original, refined = node.VTSMiniMaxH3ICRefine().execute(**data)
    assert original["samples"].tensors[0].shape == (1, 24, 2, 2, 2)
    assert torch.equal(original["samples"].tensors[1], refined["samples"].tensors[1])
