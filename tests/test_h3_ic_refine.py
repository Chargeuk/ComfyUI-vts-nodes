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
                audio_mode="Input Audio", refine_seed=42, refine_prompt="detail")


def patch_pipeline(monkeypatch):
    seen = []
    monkeypatch.setattr(node, "prepare_ic_options",
                        lambda *a: (torch.tensor([0.5, 0.0]), "silence", "source", "cache", "basis"))
    def fake_refine(*a, **kwargs):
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
    data.update(refine_passes=int(mode == "Refine"), upscale_refine_passes=int(mode != "Refine"),
                audio_mode=audio_mode, upscale_model="upscaler", upscale_width=64, upscale_height=32)
    original, refined, count = node.VTSMiniMaxH3ICRefine().execute(**data)
    assert count == 5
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
    original, refined, count = node.VTSMiniMaxH3ICRefine().execute(
        **inputs(), latent_return_type=first, latent_output_dir=str(tmp_path),
        refined_latent_return_type=second, refined_latent_output_dir=str(tmp_path))
    assert count == 5
    assert isinstance(original, DiskLatent) == (first == "DiskLatent")
    assert isinstance(refined, DiskLatent) == (second == "DiskLatent")


def test_rejects_spatial_crop(monkeypatch):
    patch_pipeline(monkeypatch)
    data = inputs()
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
    original, refined, count = node.VTSMiniMaxH3ICRefine().execute(**data)
    assert count == 5
    assert original["samples"].tensors[0].shape == (1, 24, 2, 2, 2)
    assert torch.equal(original["samples"].tensors[1], refined["samples"].tensors[1])


def test_feedback_stages_use_selected_reference_and_upscale_once(monkeypatch):
    data = inputs()
    events = []
    stage_calls = []
    class DecodeVAE(VideoVAE):
        def decode_tiled(self, latent, **kwargs):
            events.append(("decode", float(latent[0, 0, 0, 0, 0])))
            return torch.full((5, 32, 32, 3), float(latent[0, 0, 0, 0, 0]))
    data["video_vae"] = DecodeVAE()
    monkeypatch.setattr(node, "prepare_ic_options", lambda *a: (None, "", "", "", ""))
    def fake_refine(*a, **kw):
        stage_calls.append(kw["iterations"])
        reference = a[1]
        frames = kw["reference_frames"]
        target = a[2]["samples"].tensors[0]
        for index in range(kw["iterations"]):
            events.append(("sample", float(reference["samples"].tensors[0].flatten()[0]),
                           float(target.flatten()[0]), len(a[11]), float(frames.flatten()[0])))
            target.add_(1)
            if kw["feedback"] is not None and index + 1 < kw["iterations"]:
                reference, frames = kw["feedback"](target)
                target = target.clone()
        return {"samples": NestedTensor((target, a[1]["samples"].tensors[1]))}
    def upscale(model, target, width, height):
        events.append(("upscale", float(target["samples"].tensors[0].flatten()[0])))
        target["samples"].tensors[0].add_(10)
        return (target,)
    monkeypatch.setattr(node, "refine", fake_refine)
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", upscale)
    original, result, count = node.VTSMiniMaxH3ICRefine().execute(
        **data, refine_passes=2, refine_reference="Last generated latent images", refine_steps=2,
        upscale_refine_passes=1, upscale_refine_reference="Last generated latent images", upscale_refine_steps=4,
        upscale_model=object(), upscale_width=64, upscale_height=32)
    assert events == [("sample", 2., 2., 3, 1.), ("decode", 3.), ("sample", 3., 3., 3, 3.),
                      ("upscale", 4.), ("decode", 4.), ("sample", 4., 14., 5, 4.)]
    assert stage_calls == [2, 1]
    assert count == 5 and torch.all(original["samples"].tensors[0] == 2)
    assert torch.all(result["samples"].tensors[0] == 15)
    assert torch.equal(original["samples"].tensors[1], result["samples"].tensors[1])


def test_zero_passes_skip_preflight_and_upscale(monkeypatch):
    data = inputs()
    def unexpected(*args, **kwargs):
        raise AssertionError("disabled stage ran")
    monkeypatch.setattr(node, "prepare_ic_options", unexpected)
    monkeypatch.setattr(node, "refine", unexpected)
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", unexpected)
    original, refined, count = node.VTSMiniMaxH3ICRefine().execute(**data, refine_passes=0, upscale_refine_passes=0)
    assert count == 5
    assert torch.equal(original["samples"].tensors[0], refined["samples"].tensors[0])
    assert torch.equal(original["samples"].tensors[1], refined["samples"].tensors[1])


def test_last_used_reference_carries_across_stages_and_custom_sigmas(monkeypatch):
    data = inputs()
    class DecodeVAE(VideoVAE):
        def decode_tiled(self, latent, **kwargs):
            return torch.full((5, 32, 32, 3), float(latent.flatten()[0]))
    data["video_vae"] = DecodeVAE()
    seen = []
    monkeypatch.setattr(node, "prepare_ic_options", lambda *a: (None, "", "", "", ""))
    def fake_refine(*a, **kw):
        reference, frames = a[1], kw["reference_frames"]
        target = a[2]["samples"].tensors[0]
        for index in range(kw["iterations"]):
            seen.append((float(reference["samples"].tensors[0].flatten()[0]),
                         float(frames.flatten()[0]), a[11].clone(), kw["iterations"]))
            target.add_(1)
            if kw["feedback"] is not None and index + 1 < kw["iterations"]:
                reference, frames = kw["feedback"](target)
                target = target.clone()
        return {"samples": NestedTensor((target, a[1]["samples"].tensors[1]))}
    monkeypatch.setattr(node, "refine", fake_refine)
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda model, target, width, height: (target,))
    custom = torch.tensor([0.7, 0.2, 0.0])
    node.VTSMiniMaxH3ICRefine().execute(**data, refine_passes=2,
        refine_reference="Last generated latent images", upscale_refine_passes=2,
        upscale_refine_reference="Last used images", upscale_refine_sigmas=custom,
        upscale_model=object(), upscale_width=64, upscale_height=32)
    assert [item[:2] for item in seen] == [(2., 1.), (3., 3.), (3., 3.), (3., 3.)]
    assert seen[-1][3] == 2 and torch.equal(seen[-1][2], custom)


def test_randomize_pass_seeds_are_reproducible_unique_across_stages(monkeypatch):
    import random
    data = inputs()
    collected = []
    monkeypatch.setattr(node, "prepare_ic_options", lambda *a: (None, "", "", "", ""))
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda model, target, width, height: (target,))
    def fake_refine(*args, **kwargs):
        provider = kwargs["seed_for_pass"]
        collected.append([provider() if provider else args[12] for _ in range(kwargs["iterations"])])
        return args[2]
    monkeypatch.setattr(node, "refine", fake_refine)
    def execute(randomize):
        collected.clear()
        node.VTSMiniMaxH3ICRefine().execute(**data, refine_passes=2, upscale_refine_passes=3,
            upscale_model=object(), upscale_width=64, upscale_height=32, randomize_pass_seeds=randomize)
        return [x for stage in collected for x in stage]
    fixed = execute(False)
    first = execute(True)
    second = execute(True)
    rng = random.Random(42)
    expected = [42]
    while len(expected) < 5:
        value = rng.getrandbits(64)
        if value not in expected:
            expected.append(value)
    assert fixed == [42] * 5
    assert first == second == expected and len(set(first)) == 5


def test_randomize_seed_collision_is_skipped_and_zero_passes_do_not_create_rng(monkeypatch):
    data = inputs()
    events = []
    class FakeRandom:
        def __init__(self, seed):
            events.append(("init", seed))
            self.values = iter([42, 7, 7, 8])
        def getrandbits(self, bits):
            assert bits == 64
            return next(self.values)
    monkeypatch.setattr(node.random, "Random", FakeRandom)
    monkeypatch.setattr(node, "prepare_ic_options", lambda *a: (None, "", "", "", ""))
    def fake_refine(*args, **kwargs):
        events.extend(kwargs["seed_for_pass"]() for _ in range(kwargs["iterations"]))
        return args[2]
    monkeypatch.setattr(node, "refine", fake_refine)
    node.VTSMiniMaxH3ICRefine().execute(**data, refine_passes=0, randomize_pass_seeds=True)
    assert events == []
    node.VTSMiniMaxH3ICRefine().execute(**data, refine_passes=3, randomize_pass_seeds=True)
    assert events == [42, ("init", 42), 7, 8]
