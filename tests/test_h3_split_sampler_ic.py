"""CPU fixture coverage for the combined H3 IC node and its temporary hooks."""

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn
from safetensors import SafetensorError
from safetensors.torch import save_file

from comfy.cli_args import args
args.cpu = True
from comfy.nested_tensor import NestedTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "vtsUtils"))
import VTS_H3SplitSamplerIC as node
import VTS_H3SplitSampler as legacy
import vts_h3_ic as runtime
from vts_h3_ic_adapters import AdapterInjection, LinearDelta, run_with_hooks
from vts_h3_ic_projection import ICProjectionHooks


@contextmanager
def fake_patcher_adapters(_patcher, hooks, blocks):
    manager = AdapterInjection(hooks, blocks)
    try:
        manager.inject()
        yield
    finally:
        manager.eject()


def latent():
    video = torch.arange(24 * 2 * 2 * 2, dtype=torch.float32).reshape(1, 24, 2, 2, 2)
    audio = torch.arange(32 * 2 * 9, dtype=torch.float32).reshape(1, 32, 2, 9)
    return {"samples": NestedTensor((video, audio)), "tag": "preserved"}


def node_args():
    return dict(model=object(), positive=object(), negative=object(), latent_image=latent(), sampler=object(),
                sigmas=torch.tensor([1.0, 0.5, 0.0]), split_step=1, seed=8, cfg=2.0,
                upscale_and_refine=False)


def test_disabled_reuses_first_pass_and_output_alias(monkeypatch):
    args = node_args()
    draft = latent()
    stage_one, stage_two = object(), object()
    seen = []

    def first(self, *pos, **kw):
        seen.append((pos, kw))
        return draft, None

    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", first)
    monkeypatch.setattr(node, "refine", lambda *a, **k: pytest.fail("disabled IC ran"))
    args.update(stage_1_lora_stack=stage_one, stage_2_lora_stack=stage_two)
    original, second = node.VTSMiniMaxH3SplitSamplerIC().sample(**args)
    assert original is second and original is draft
    assert seen[0][0][-1] is False
    assert seen[0][1] == {"stage_1_lora_stack": stage_one, "stage_2_lora_stack": stage_two}


def test_disabled_first_pass_matches_existing_sampler(monkeypatch):
    args = node_args()
    seen = []
    def prepare(model, first, second, **kwargs):
        return model, None
    def sample(model, latent_image, sampler, sigmas, seed, cfg, positive, negative, *rest, **kwargs):
        seen.append((model, sampler, sigmas, seed, cfg, positive, negative))
        return latent_image.copy()
    monkeypatch.setattr(legacy, "prepare_stage_loras", prepare)
    monkeypatch.setattr(legacy, "_sample", sample)
    expected = legacy.VTSMiniMaxH3SplitSampler().sample(**args)
    actual = node.VTSMiniMaxH3SplitSamplerIC().sample(**args)
    assert seen[0] == seen[1]
    torch.testing.assert_close(actual[0]["samples"].tensors[0], expected[0]["samples"].tensors[0])
    assert actual[0] is actual[1]


@pytest.mark.parametrize("schedule,expected", [(node._SCHEDULE[0], 4), (node._SCHEDULE[1], 5), (node._SCHEDULE[2], 3)])
def test_node_phase_flow_and_custom_schedule(monkeypatch, schedule, expected):
    args = node_args()
    original, upscaled, refined = latent(), latent(), latent()
    seen = []
    monkeypatch.setattr(node, "preflight", lambda *a: None)
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", lambda *a, **k: (original, None))
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda *a: (upscaled,))
    monkeypatch.setattr(node, "refine", lambda *a, **kw: seen.append(a) or refined)
    args.update(upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object(),
                refinement_sigma_schedule=schedule, refine_sigmas=torch.tensor([0.9, 0.4, 0.0]), refine_seed=-1)
    result = node.VTSMiniMaxH3SplitSamplerIC().sample(**args)
    assert result == (original, refined)
    assert seen[0][0] is args["model"] and seen[0][1] is original and seen[0][2] is upscaled
    assert len(seen[0][11]) == expected and seen[0][12] == args["seed"]


def test_independent_disk_output_controls_and_disabled_alias(tmp_path, monkeypatch):
    args = node_args()
    draft = latent()
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", lambda *a, **k: (draft, None))
    original, second = node.VTSMiniMaxH3SplitSamplerIC().sample(
        **args, latent_return_type="DiskLatent", latent_output_dir=str(tmp_path),
        upscaled_latent_return_type="Tensor")
    assert original is second
    assert original is not draft


def test_enabled_outputs_use_independent_disk_controls(tmp_path, monkeypatch):
    args = node_args()
    original, upscaled, refined = latent(), latent(), latent()
    monkeypatch.setattr(node, "preflight", lambda *a: None)
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", lambda *a, **k: (original, None))
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda *a: (upscaled,))
    monkeypatch.setattr(node, "refine", lambda *a, **kw: refined)
    args.update(upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object())
    first, second = node.VTSMiniMaxH3SplitSamplerIC().sample(
        **args, latent_return_type="DiskLatent", latent_output_dir=str(tmp_path),
        upscaled_latent_return_type="Tensor")
    assert first is not original and second is refined


def test_preflight_missing_required_asset_stops_before_first_pass(monkeypatch, tmp_path):
    args = node_args()
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original",
                        lambda *a, **k: pytest.fail("draft sampling started before asset check"))
    monkeypatch.setattr(runtime, "_path", lambda name: str(tmp_path / name))
    args.update(upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object(),
                ic_lora="ic", lms_lora="lms", silence_path=str(tmp_path / "missing.safetensors"))
    with pytest.raises(ValueError, match="registered"):
        node.VTSMiniMaxH3SplitSamplerIC().sample(**args)


def test_preflight_missing_ic_stops_before_first_pass(monkeypatch, tmp_path):
    args = node_args()
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original",
                        lambda *a, **k: pytest.fail("draft sampling started before asset check"))
    def missing(name):
        raise FileNotFoundError(f"Missing adapter {name}")
    monkeypatch.setattr(runtime, "_path", missing)
    node.ic_paths.register_paths()
    monkeypatch.setitem(node.ic_paths.folder_paths.folder_names_and_paths, node.ic_paths.SILENCE, ([str(tmp_path)], {".safetensors"}))
    (tmp_path / "silence").touch()
    args.update(upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object(),
                ic_lora="missing-ic", lms_lora="lms", silence_path=str(tmp_path / "silence"))
    with pytest.raises(FileNotFoundError, match="missing-ic"):
        node.VTSMiniMaxH3SplitSamplerIC().sample(**args)


def test_preflight_disabled_strength_and_no_hyperflow_skip_irrelevant_paths(tmp_path, monkeypatch):
    silence = tmp_path / "silence.safetensors"
    silence.touch()
    monkeypatch.setattr(runtime, "_path", lambda name: pytest.fail("irrelevant adapter path checked"))
    runtime.preflight("None", "None", "None", 0, 0, node._ACCEL[1], str(silence), "missing", "")


def test_reference_uses_draft_latent_without_reencoding(monkeypatch):
    draft = latent()
    frames = torch.rand(5, 32, 32, 3)
    vae = SimpleNamespace(decode_tiled=lambda *a, **k: frames)
    calls = []
    cond = [[torch.ones(1), {}]]
    def encode(*args, **kwargs):
        calls.append((args, kwargs))
        return (cond, None)
    monkeypatch.setattr(runtime.MiniMaxH3ReferenceToVideo, "execute", encode)
    out = runtime._reference(object(), vae, draft, 64, 64, "trees")
    assert calls[0][1]["vae"] is None and calls[0][1]["ref_videos"]["ref_video_1"] is frames
    assert "<Video 1>" in calls[0][0][1]
    assert out[0][1]["minimax_refs"][0]["latent"] is draft["samples"].tensors[0]


def test_silence_longer_duration_encodes_actual_audio(tmp_path):
    path = tmp_path / "silence.safetensors"
    save_file({"silent_latent": torch.ones(1, 3, 2, 32)}, str(path))
    audio = torch.ones(1, 32, 2, 9)
    with pytest.raises(ValueError, match="too short"):
        runtime._silence(str(path), audio)
    seen = []
    def encode(waveform):
        seen.append(waveform)
        return torch.zeros(1, 32, 2, 10)
    value = runtime._silence(str(path), audio, SimpleNamespace(encode=encode, audio_sample_rate=32000))
    assert seen[0].shape[0] == 1 and seen[0].shape[-1] == 2 and not seen[0].any()
    assert value.shape == audio.shape and not value.any()


def test_official_silence_audio_latents_layout_and_auxiliary_keys(tmp_path):
    path = tmp_path / "official-silence.safetensors"
    official = torch.arange(2 * 32 * 207, dtype=torch.float32).reshape(2, 32, 207).to(torch.bfloat16)
    save_file({"audio_latents": official, "auxiliary": torch.ones(1)}, str(path))
    audio = torch.zeros(1, 32, 2, 207)
    result = runtime._silence(str(path), audio)
    torch.testing.assert_close(result, official.permute(1, 0, 2).unsqueeze(0).float())


def test_silence_finds_unambiguous_compatible_tensor_with_auxiliary_keys(tmp_path):
    path = tmp_path / "silence-compat.safetensors"
    latent = torch.ones(2, 32, 9)
    save_file({"silence": latent, "auxiliary": torch.ones(1)}, str(path))
    output = runtime._silence(str(path), torch.zeros(1, 32, 2, 9))
    torch.testing.assert_close(output, latent.permute(1, 0, 2).unsqueeze(0))


@pytest.mark.parametrize("hyperflow", [False, True])
@pytest.mark.parametrize("native_width", [8, 16])
def test_conventional_lms_uses_canonical_coordinates_in_both_modes(tmp_path, monkeypatch, hyperflow, native_width):
    basis = tmp_path / "canonical.safetensors"
    save_file({"diffusion_model.adaln_t_table": torch.full((3, 8), 2.0)}, str(basis))
    layer = nn.Linear(native_width, 1, bias=False)
    layer.weight.data.zero_()
    class Model:
        use_adaln_curves = native_width == 8
        def __init__(self):
            self.blocks = [SimpleNamespace(adaln_proj=SimpleNamespace(linear=layer))]
            self.final_layer = SimpleNamespace(adaln_proj=SimpleNamespace(linear=nn.Linear(native_width, 1)))
        def _time_embedding(self, times, device, dtype):
            return torch.full((len(times), native_width), 7.0)
        def _run_blocks(self, h, embedding, segments, layout, options):
            return layer(embedding), segments
    dm = Model()
    model = SimpleNamespace(model=SimpleNamespace(diffusion_model=dm))
    factors = {"diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": torch.ones(1, 8),
               "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight": torch.ones(1, 1)}
    assert all(runtime._CURVE.fullmatch(key) for key in factors)
    curves = runtime._curve_hooks(model, factors, 1.0, str(basis))
    hooks = []
    if hyperflow:
        class Provider:
            sigmas = torch.tensor([0.5, 0.0])
            def projection(self, index, step, role):
                return torch.tensor([5.0])
        projection = ICProjectionHooks(dm, Provider())
        projection.curve_states.append(curves[0])
        hooks.append(projection)
    hooks.extend(curves)
    layout = SimpleNamespace(segments=[(0, 1, "video")])
    def invoke():
        embedding = dm._time_embedding([0.5], "cpu", torch.float32)
        return dm._run_blocks(None, embedding, [(0, 1, 0)], layout, {})
    result, segments = run_with_hooks(hooks, invoke)
    row = segments[0][2] // 3
    assert result[row].item() == pytest.approx(21.0 if hyperflow else 16.0)
    assert "forward" not in layer.__dict__


def test_automatic_registered_canonical_basis(tmp_path, monkeypatch):
    import hashlib
    basis = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    path = tmp_path / "stock_ref2va.safetensors"
    save_file({"diffusion_model.adaln_t_table": basis}, str(path))
    sidecar = tmp_path / ("._" + path.name)
    sidecar.write_bytes(b"\xff" * 4096)
    monkeypatch.setattr(runtime, "_CANONICAL_TABLE_SHA256", hashlib.sha256(basis.numpy().tobytes()).hexdigest())
    monkeypatch.setattr(runtime.folder_paths, "get_filename_list", lambda kind: [sidecar.name, path.name])
    monkeypatch.setitem(runtime.folder_paths.folder_names_and_paths, "diffusion_models", ([str(tmp_path)], {".safetensors"}))
    torch.testing.assert_close(runtime._basis_table(""), basis)
    with pytest.raises(SafetensorError):
        runtime._basis_table(str(sidecar))


def test_virtual_projection_rows_keep_colliding_endpoints_separate():
    class Provider:
        sigmas = torch.tensor([0.0005, 0.0])
        def projection(self, index, step, role):
            return torch.tensor([{"reference": 2.0, "target": 7.0, "audio": 11.0}[role]])

    class Model:
        def __init__(self):
            block = SimpleNamespace(adaln_proj=SimpleNamespace(linear=nn.Linear(1, 1)))
            self.blocks = [block]
            self.final_layer = SimpleNamespace(adaln_proj=SimpleNamespace(linear=nn.Linear(1, 1)))
        def _time_embedding(self, unique, device, dtype):
            return torch.zeros(len(unique), 1)
        def _run_blocks(self, h, embedding, segments, layout, options):
            return self.blocks[0].adaln_proj.linear(embedding), segments

    model = Model()
    hooks = ICProjectionHooks(model, Provider())
    layout = SimpleNamespace(segments=[(0, 1, "ref_img"), (1, 2, "video"), (2, 3, "audio")])
    def execute():
        embedding = model._time_embedding([0.9995, 1.0], "cpu", torch.float32)
        return model._run_blocks(None, embedding, [(0, 1, 0), (1, 2, 0), (2, 3, 5)], layout, {})
    result, segments = run_with_hooks([hooks], execute)
    values = [result[row // 3, 0].item() for _, _, row in segments]
    assert values == [2.0, 7.0, 11.0]
    assert "_time_embedding" not in model.__dict__ and "_run_blocks" not in model.__dict__
    assert "forward" not in model.blocks[0].adaln_proj.linear.__dict__


@pytest.mark.parametrize("acceleration", node._ACCEL)
@pytest.mark.parametrize("audio_mode", runtime.AUDIO_MODES)
def test_ic_hooks_cover_condition_preparation_and_preserve_audio(monkeypatch, acceleration, audio_mode):
    monkeypatch.setattr(runtime, "patcher_adapters", fake_patcher_adapters)
    draft, upscaled = latent(), latent()
    video, audio = draft["samples"].tensors
    original_audio = audio.clone()
    token_layer = nn.Linear(1, 1, bias=False)
    token_layer.weight.data.zero_()
    dm = SimpleNamespace(token_layer=token_layer, blocks=[], token_refiner=SimpleNamespace(blocks=[]))
    sampling = object()
    shifted = object()
    base = SimpleNamespace(diffusion_model=dm, model_sampling=sampling)
    model = SimpleNamespace(model=base, object_patches={}, model_options={"transformer_options": {}})
    clone = SimpleNamespace(model=base, object_patches={"model_sampling": shifted}, object_patches_backup={},
                            model_options={"transformer_options": {"minimax_h3_sigma_shift_audio": 12.0,
                                                                   "minimax_h3_sigma_shift_video": 12.0}})
    hook = LinearDelta(token_layer, torch.ones(1, 1), torch.ones(1, 1))
    monkeypatch.setattr(runtime.MiniMaxH3SigmaShift, "execute", lambda *a: (clone,))
    monkeypatch.setattr(runtime, "_reference", lambda *a: [[torch.ones(1), {}]])
    def silence(*args):
        if audio_mode == "Original draft audio":
            pytest.fail("original-audio mode must not load or encode silence")
        return torch.zeros_like(audio)
    monkeypatch.setattr(runtime, "_silence", silence)
    monkeypatch.setattr(runtime, "_path", lambda name: name)
    monkeypatch.setattr(runtime, "_load_adapter", lambda name: ({"dummy": torch.ones(1)}, {"lora_alpha": "1", "lora_rank": "1"}))
    monkeypatch.setattr(runtime, "diffusers_hooks", lambda dm, tensors, *a, **kw: [hook] if not kw else [])
    monkeypatch.setattr(runtime, "_diffusers_pairs", lambda tensors, **kw: tensors)
    monkeypatch.setattr(runtime.comfy.sample, "prepare_noise", lambda samples, *a: NestedTensor(tuple(torch.ones_like(t) for t in samples.tensors)))
    monkeypatch.setattr(runtime.latent_preview, "prepare_callback", lambda *a: lambda *a: None)
    monkeypatch.setattr(runtime.comfy.samplers, "sampler_object", lambda name: object())
    if acceleration == node._ACCEL[0]:
        monkeypatch.setattr(runtime, "prepare_timestep_data", lambda *a, **k: SimpleNamespace(cache_hit=True, sigmas=torch.tensor([0.5, 0.0])))
        monkeypatch.setattr(runtime, "ICProjectionHooks", lambda *a: SimpleNamespace(inject=lambda: None, eject=lambda: None, set_step=lambda step: None, curve_states=[]))
    else:
        monkeypatch.setattr(runtime, "prepare_timestep_data", lambda *a, **k: pytest.fail("No-HF called provider"))

    def sample(model, noise, cfg, sampler, sigmas, positive, negative, samples, **kwargs):
        # Native process_conds runs inside sample_custom before its inner sampling hooks.
        clone.object_patches_backup["model_sampling"] = base.model_sampling
        base.model_sampling = shifted
        torch.testing.assert_close(token_layer(torch.ones(1, 1)), torch.ones(1, 1))
        actual_audio = samples.tensors[1]
        expected_audio = original_audio if audio_mode == "Original draft audio" else torch.zeros_like(audio)
        torch.testing.assert_close(actual_audio, expected_audio, rtol=0, atol=0)
        assert actual_audio is not audio and actual_audio.data_ptr() != audio.data_ptr()
        assert actual_audio.shape == audio.shape and actual_audio.dtype == audio.dtype and actual_audio.device == audio.device
        assert torch.count_nonzero(noise.tensors[1]) == 0
        assert torch.count_nonzero(kwargs["noise_mask"].tensors[1]) == 0
        kwargs["callback"](0, None, None, 1)
        actual_audio.add_(123)  # Simulate a sampler modifying its private input.
        return NestedTensor((samples.tensors[0] + 1, actual_audio))
    monkeypatch.setattr(runtime.comfy.sample, "sample_custom", sample)
    output = runtime.refine(model, draft, upscaled, object(), object(), "ic", "hf", "lms", 1, 0,
                            acceleration, torch.tensor([0.5, 0.0]), 5, "", "silence", "", "cache", "", None, audio_mode)
    assert output["samples"].tensors[1] is audio
    torch.testing.assert_close(audio, original_audio, rtol=0, atol=0)
    torch.testing.assert_close(output["samples"].tensors[0], upscaled["samples"].tensors[0] + 1)
    assert "forward" not in token_layer.__dict__ and "comfy_force_forward" not in token_layer.__dict__
    assert base.model_sampling is sampling and not clone.object_patches_backup
    assert not clone.object_patches and not clone.model_options["transformer_options"]


@pytest.mark.parametrize("exc", [RuntimeError("inference failed"), KeyboardInterrupt()])
def test_hooks_restore_original_forward_and_flags_on_failure(exc):
    layer = nn.Linear(1, 1)
    hook = LinearDelta(layer, torch.ones(1, 1), torch.ones(1, 1))
    def fail():
        raise exc
    with pytest.raises(type(exc)):
        run_with_hooks([hook], fail)
    assert "forward" not in layer.__dict__ and "comfy_force_forward" not in layer.__dict__


@pytest.mark.parametrize("exc", [RuntimeError("sample failed"), KeyboardInterrupt()])
@pytest.mark.parametrize("preexisting_backup", [False, True])
def test_refinement_failure_restores_sampling_and_hook(monkeypatch, exc, preexisting_backup):
    monkeypatch.setattr(runtime, "patcher_adapters", fake_patcher_adapters)
    draft, upscaled = latent(), latent()
    audio = draft["samples"].tensors[1]
    saved_audio = audio.clone()
    layer = nn.Linear(1, 1)
    original_sampling, temporary_sampling = object(), object()
    baseline_sampling = object()
    shared_backups = {"model_sampling": baseline_sampling} if preexisting_backup else {}
    base = SimpleNamespace(diffusion_model=SimpleNamespace(layer=layer, blocks=[], token_refiner=SimpleNamespace(blocks=[])), model_sampling=original_sampling)
    model = SimpleNamespace(model=base, object_patches={"model_sampling": original_sampling} if preexisting_backup else {},
                            object_patches_backup=shared_backups, model_options={"transformer_options": {}})
    clone = SimpleNamespace(model=base, object_patches={"model_sampling": temporary_sampling},
                            object_patches_backup=shared_backups, model_options={"transformer_options": {}})
    hook = LinearDelta(layer, torch.ones(1, 1), torch.ones(1, 1))
    monkeypatch.setattr(runtime.MiniMaxH3SigmaShift, "execute", lambda *a: (clone,))
    monkeypatch.setattr(runtime, "_reference", lambda *a: [])
    monkeypatch.setattr(runtime, "_silence", lambda *a: torch.zeros_like(audio))
    monkeypatch.setattr(runtime, "_path", lambda value: value)
    monkeypatch.setattr(runtime, "_load_adapter", lambda value: ({"dummy": torch.ones(1)}, {}))
    monkeypatch.setattr(runtime, "_diffusers_pairs", lambda value: value)
    monkeypatch.setattr(runtime, "diffusers_hooks", lambda *a: [hook])
    monkeypatch.setattr(runtime.comfy.sample, "prepare_noise", lambda value, *a: NestedTensor(tuple(torch.zeros_like(t) for t in value.tensors)))
    monkeypatch.setattr(runtime.latent_preview, "prepare_callback", lambda *a: lambda *a: None)
    monkeypatch.setattr(runtime.comfy.samplers, "sampler_object", lambda name: object())
    def fail(*a, **kw):
        clone.object_patches_backup.setdefault("model_sampling", original_sampling)
        base.model_sampling = temporary_sampling
        raise exc
    monkeypatch.setattr(runtime.comfy.sample, "sample_custom", fail)
    with pytest.raises(type(exc)):
        runtime.refine(model, draft, upscaled, object(), object(), "ic", "", "", 1, 0,
                       node._ACCEL[1], torch.tensor([0.5, 0.0]), 1, "", "", "", "", "")
    assert base.model_sampling is original_sampling
    if preexisting_backup:
        assert shared_backups["model_sampling"] is baseline_sampling
        assert clone.object_patches["model_sampling"] is original_sampling
    else:
        assert "model_sampling" not in shared_backups
    assert "forward" not in layer.__dict__ and "comfy_force_forward" not in layer.__dict__
    torch.testing.assert_close(audio, saved_audio, rtol=0, atol=0)


def test_native_adaln_projection_handles_virtual_rows():
    from comfy.ldm.minimax.model import AdalnProj
    projection = AdalnProj(t_dim=1, hidden=1, expand=6, modalities=3, operations=nn)
    values = projection(torch.ones(4, 1))
    assert len(values) == 6
    assert all(item.shape == (12, 1) for item in values)


@pytest.fixture
def ic_model_roots(tmp_path, monkeypatch):
    paths = node.ic_paths
    folder_paths = paths.folder_paths
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    monkeypatch.setattr(folder_paths, "filename_list_cache", {})
    roots = {}
    for category in (paths.SILENCE, paths.REFERENCE, paths.TIMESTEPS, "loras", "diffusion_models", "checkpoints"):
        root = tmp_path / "external" / category
        root.mkdir(parents=True)
        roots[category] = root
        monkeypatch.setitem(folder_paths.folder_names_and_paths, category, ([str(root)], {".safetensors", ".json"}))
    return roots


def test_ic_dropdown_defaults_and_dynamic_registered_roots(ic_model_roots):
    paths = node.ic_paths
    roots = ic_model_roots
    names = ["open_h3_regenerate_2k_ic_lora.safetensors", "minimax_h3_hyperflow_8step_v1.0.safetensors",
             "minimax_h3_lms_v1.0_r64.safetensors"]
    (roots["loras"] / "minimax-h3").mkdir()
    for name in names:
        (roots["loras"] / "minimax-h3" / name).touch()
    (roots[paths.SILENCE] / "silence_audio_124f.safetensors").touch()
    (roots[paths.REFERENCE] / "h3-ic-reference.safetensors").touch()
    (roots[paths.TIMESTEPS] / "default").mkdir()
    (roots["checkpoints"] / "basis.safetensors").touch()
    options = node.VTSMiniMaxH3SplitSamplerIC.INPUT_TYPES()["optional"]
    for field, name in zip(("ic_lora", "hyperflow_lora", "lms_lora"), names):
        assert options[field][1]["default"] == "minimax-h3/" + name
    assert options["silence_path"][1]["default"] == "silence_audio_124f.safetensors"
    assert options["timestep_source"][1]["default"] == paths.AUTO
    assert "h3-ic-reference.safetensors" in options["timestep_source"][0]
    assert options["timestep_cache"][1]["default"] == "default"
    assert "checkpoints/basis.safetensors" in options["canonical_basis_path"][0]
    for field in ("ic_lora", "silence_path", "timestep_source", "timestep_cache", "canonical_basis_path"):
        assert all(not os.path.isabs(value) for value in options[field][0])
    (roots[paths.SILENCE] / "new.safetensors").touch()
    assert "new.safetensors" in paths.file_options(paths.SILENCE)


def test_ic_missing_assets_and_registered_external_resolution(ic_model_roots):
    paths = node.ic_paths
    roots = ic_model_roots
    paths.register_paths()
    assert paths.file_options(paths.SILENCE) == []
    assert paths.directory_options(paths.TIMESTEPS) == []
    with pytest.raises(ValueError):
        paths.resolve_file(paths.SILENCE, "missing.safetensors")
    with pytest.raises(ValueError):
        paths.resolve_directory(paths.TIMESTEPS, "missing")
    file = roots[paths.SILENCE] / "sound.safetensors"
    file.touch()
    directory = roots[paths.TIMESTEPS] / "cache"
    directory.mkdir()
    assert paths.resolve_file(paths.SILENCE, "sound.safetensors") == str(file)
    assert paths.resolve_file(paths.SILENCE, str(file), legacy_absolute=True) == str(file)
    assert paths.resolve_directory(paths.TIMESTEPS, "cache") == str(directory)


@pytest.mark.parametrize("bad", ["../escape.safetensors", "/etc/passwd", "C:/escape.safetensors", "nested/../../escape", "nested\\escape"])
def test_ic_rejects_untrusted_selections(ic_model_roots, bad):
    paths = node.ic_paths
    paths.register_paths()
    with pytest.raises(ValueError):
        paths.resolve_file(paths.SILENCE, bad)
    with pytest.raises(ValueError):
        paths.resolve_directory(paths.TIMESTEPS, bad)
    with pytest.raises(ValueError):
        runtime._path(bad)
    with pytest.raises(ValueError):
        paths.resolve_basis("diffusion_models/" + bad)


def test_ic_rejects_symlink_escape(ic_model_roots, tmp_path):
    paths = node.ic_paths
    paths.register_paths()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "asset.safetensors").touch()
    (ic_model_roots[paths.SILENCE] / "escape.safetensors").symlink_to(outside / "asset.safetensors")
    (ic_model_roots[paths.TIMESTEPS] / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        paths.resolve_file(paths.SILENCE, "escape.safetensors")
    with pytest.raises(ValueError):
        paths.resolve_directory(paths.TIMESTEPS, "escape")
    assert "escape.safetensors" not in paths.file_options(paths.SILENCE)
    assert "escape" not in paths.directory_options(paths.TIMESTEPS)


def test_ic_disabled_paths_are_ignored(monkeypatch):
    args = node_args()
    draft = latent()
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", lambda *a, **k: (draft, None))
    args.update(silence_path="../../bad", timestep_source="../../bad", timestep_cache="../../bad",
                canonical_basis_path="../../bad", ic_lora="../../bad", hyperflow_lora="../../bad", lms_lora="../../bad")
    assert node.VTSMiniMaxH3SplitSamplerIC().sample(**args) == (draft, draft)


def test_ic_hyperflow_and_lms_disabled_ignore_paths(ic_model_roots, monkeypatch):
    paths = node.ic_paths
    silence = ic_model_roots[paths.SILENCE] / "sound.safetensors"
    silence.touch()
    args = node_args()
    draft = latent()
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", lambda *a, **k: (draft, None))
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda *a: (draft,))
    monkeypatch.setattr(node, "refine", lambda *a, **kw: draft)
    args.update(upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object(),
                strength_ic=0, strength_lms=0, silence_path="sound.safetensors",
                additional_ic_acceleration=node._ACCEL[1], timestep_source="../../bad", timestep_cache="../../bad",
                canonical_basis_path="../../bad", hyperflow_lora="../../bad", lms_lora="../../bad")
    assert node.VTSMiniMaxH3SplitSamplerIC().sample(**args) == (draft, draft)


def test_ic_empty_defaults_do_not_require_downloads(ic_model_roots):
    options = node.VTSMiniMaxH3SplitSamplerIC.INPUT_TYPES()["optional"]
    for field in ("ic_lora", "hyperflow_lora", "lms_lora", "silence_path", "timestep_cache"):
        assert options[field][1]["default"] == "None"
    assert options["timestep_source"][1]["default"] == node.ic_paths.AUTO
    assert options["canonical_basis_path"][1]["default"] == node.ic_paths.AUTO


@pytest.mark.parametrize("source", ["Auto", "h3-ic-reference.safetensors"])
def test_ic_resolves_cache_and_selected_reference_at_node_boundary(ic_model_roots, monkeypatch, source):
    paths = node.ic_paths
    roots = ic_model_roots
    (roots[paths.SILENCE] / "sound.safetensors").touch()
    (roots[paths.REFERENCE] / "h3-ic-reference.safetensors").touch()
    (roots[paths.TIMESTEPS] / "default").mkdir()
    (roots["checkpoints"] / "basis.safetensors").touch()
    draft = latent()
    seen = []
    monkeypatch.setattr(node, "preflight", lambda *args: seen.append(args))
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", lambda *a, **k: (draft, None))
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda *a: (draft,))
    monkeypatch.setattr(node, "refine", lambda *args, **kw: seen.append(args) or draft)
    args = node_args()
    args.update(upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object(),
                silence_path="sound.safetensors", timestep_source=source, timestep_cache="default",
                canonical_basis_path="checkpoints/basis.safetensors")
    node.VTSMiniMaxH3SplitSamplerIC().sample(**args)
    expected_source = "" if source == "Auto" else str(roots[paths.REFERENCE] / source)
    assert seen[0][-4:-1] == (str(roots[paths.SILENCE] / "sound.safetensors"), expected_source,
                             str(roots[paths.TIMESTEPS] / "default"))
    assert seen[1][-6:-2] == (str(roots[paths.SILENCE] / "sound.safetensors"), expected_source,
                              str(roots[paths.TIMESTEPS] / "default"), str(roots["checkpoints"] / "basis.safetensors"))


def test_ic_dropdowns_exclude_appledouble_sidecars(ic_model_roots):
    roots = ic_model_roots
    paths = node.ic_paths
    fields = (("ic_lora", "loras"), ("silence_path", paths.SILENCE),
              ("timestep_source", paths.REFERENCE), ("canonical_basis_path", "diffusion_models"),
              ("canonical_basis_path", "checkpoints"))
    for _, category in fields:
        folder = roots[category] / "nested"
        folder.mkdir()
        (folder / "model.safetensors").touch()
        (folder / "._model.safetensors").write_bytes(b"metadata")
    options = node.VTSMiniMaxH3SplitSamplerIC.INPUT_TYPES()["optional"]
    for field, category in fields:
        prefix = category + "/" if field == "canonical_basis_path" else ""
        assert prefix + "nested/model.safetensors" in options[field][0]
        assert prefix + "nested/._model.safetensors" not in options[field][0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux flock cache")
def test_direct_adapter_and_basis_use_shared_file_cache(tmp_path, monkeypatch):
    import comfy.utils
    from safetensors import safe_open as actual_safe_open

    spec = importlib.util.spec_from_file_location("integration_filecache", ROOT / "py/vtsUtils/vts_filecache.py")
    cache = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cache)
    monkeypatch.setattr(comfy.utils, "load_torch_file", lambda path: path)
    cache.install(tmp_path)
    opened = []
    def tracking_open(path, *args, **kwargs):
        opened.append(Path(path))
        return actual_safe_open(path, *args, **kwargs)
    monkeypatch.setattr(runtime, "safe_open", tracking_open)

    basis = tmp_path / "basis.safetensors"
    table = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    save_file({"model.adaln_t_table": table}, str(basis))
    assert torch.equal(runtime._basis_table(str(basis)), table)
    objects = tmp_path / "tmp/filecache/objects"
    assert opened[-1] == basis and not list(objects.iterdir())
    # A previously cached checkpoint is used even by a selective basis probe.
    snapshot = comfy.utils.load_torch_file(basis)
    assert torch.equal(runtime._basis_table(str(basis)), table)
    assert opened[-1] == Path(snapshot)

    adapter = tmp_path / "adapter.safetensors"
    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    save_file({"adapter.lora_A.weight": weight}, str(adapter), metadata={"lora_alpha": "2"})
    tensors, metadata = runtime._load_adapter(str(adapter))
    assert torch.equal(tensors["adapter.lora_A.weight"], weight)
    assert metadata == {"lora_alpha": "2"}
    assert opened[-1].parent == objects and opened[-1] != adapter
    assert runtime._load_adapter(str(adapter))[1] == metadata
    assert opened[-1] == Path(comfy.utils.load_torch_file(adapter))


def test_ic_audio_mode_schema_and_backward_compatible_defaults(ic_model_roots):
    import inspect
    options = node.VTSMiniMaxH3SplitSamplerIC.INPUT_TYPES()["optional"]
    choices, config = options["audio_mode"]
    assert choices == ["Silence", "Original draft audio"]
    assert config["default"] == "Silence"
    assert list(options).index("audio_mode") == list(options).index("canonical_basis_path") + 1
    sample = node.VTSMiniMaxH3SplitSamplerIC.sample._vts_latent_original
    sample_parameters = inspect.signature(sample).parameters
    assert list(sample_parameters)[-3:] == ["audio_vae", "audio_mode", "ic_iterations"]
    assert sample_parameters["audio_mode"].default == "Silence"
    assert sample_parameters["ic_iterations"].default == 1
    assert "refinement_steps" not in options and "refinement_start" not in options
    refine_parameters = inspect.signature(runtime.refine).parameters
    assert list(refine_parameters)[-6:] == ["audio_vae", "audio_mode", "iterations", "reference_frames", "feedback", "seed_for_pass"]
    assert refine_parameters["audio_mode"].default == "Silence"
    assert refine_parameters["iterations"].default == 1
    assert refine_parameters["reference_frames"].default is None
    assert refine_parameters["feedback"].default is None
    assert refine_parameters["seed_for_pass"].default is None
    assert inspect.signature(runtime.preflight).parameters["audio_mode"].default == "Silence"


def test_ic_original_audio_mode_skips_silence_lookup_and_preflight(monkeypatch):
    args = node_args()
    draft = latent()
    seen = []
    def resolve(category, *args, **kwargs):
        if category == node.ic_paths.SILENCE:
            pytest.fail("original-audio mode resolved a silence file")
        return "unused"
    monkeypatch.setattr(node.ic_paths, "resolve_file", resolve)
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original", lambda *a, **k: (draft, None))
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda *a: (draft,))
    monkeypatch.setattr(node, "refine", lambda *a, **kw: seen.append(a) or draft)
    args.update(upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object(),
                strength_ic=0, strength_lms=0, additional_ic_acceleration=node._ACCEL[1],
                audio_mode="Original draft audio", silence_path="../../not-resolved.safetensors")
    assert node.VTSMiniMaxH3SplitSamplerIC().sample(**args) == (draft, draft)
    assert seen[0][-1] == "Original draft audio"
    runtime.preflight("None", "None", "None", 0, 0, node._ACCEL[1], "missing", "", "", "Original draft audio")
    with pytest.raises(ValueError, match="silent-audio"):
        runtime.preflight("None", "None", "None", 0, 0, node._ACCEL[1], "missing", "", "")


def test_ic_unknown_audio_mode_rejected_before_draft_when_enabled(monkeypatch):
    args = node_args()
    monkeypatch.setattr(node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original",
                        lambda *a, **k: pytest.fail("draft started before audio mode validation"))
    args.update(upscale_and_refine=True, audio_mode="unknown")
    with pytest.raises(ValueError, match="Unknown IC refinement audio"):
        node.VTSMiniMaxH3SplitSamplerIC().sample(**args)
    with pytest.raises(ValueError, match="Unknown IC refinement audio"):
        runtime.preflight("None", "None", "None", 0, 0, node._ACCEL[1], "", "", "", "unknown")
    with pytest.raises(ValueError, match="Unknown IC refinement audio"):
        runtime.refine(None, None, None, None, None, "", "", "", 0, 0, node._ACCEL[1],
                       None, 0, "", "", "", "", "", audio_mode="unknown")
