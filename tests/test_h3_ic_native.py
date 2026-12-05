"""Tiny real Comfy H3 sampler/conditioning integration, with synthetic IC assets.

Run from the ComfyUI root with the repository tests on PYTHONPATH. No full
checkpoint or production adapter is needed. This file performs real sampling.
"""

from pathlib import Path
import sys

import pytest
import torch
from safetensors.torch import save_file

from comfy.cli_args import args
args.cpu = True
import comfy.model_management
import comfy.model_patcher
import comfy.samplers
import comfy.supported_models
from comfy.nested_tensor import NestedTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "vtsUtils"))
import VTS_H3SplitSamplerIC as node
import vts_h3_ic as runtime
import vts_h3_ic_time as timing


def tiny_h3():
    config = comfy.supported_models.MiniMaxH3(dict(
        image_model="minimax_h3", hidden_size=32, num_layers=2, token_refiner_num_layers=1,
        num_attention_heads=2, attention_head_dim=16, ffn_hidden_size=64, latents_dim=24,
        audio_latents_dim=32, text_dim=16, timestep_input_dim=256,
        time_embed_hidden_size=32, time_embed_dim=8, adaln_curve_grid=1025,
        rope_inv_freq_len=2))
    config.set_inference_dtype(torch.float32, None)
    raw = config.get_model({}, device=torch.device("cpu"))
    torch.manual_seed(617)
    with torch.no_grad():
        for name, param in raw.named_parameters():
            if "norm" in name and name.endswith("weight"):
                param.fill_(1.0)
            elif name.endswith("bias"):
                param.zero_()
            else:
                param.normal_(0.0, 0.08)
        raw.diffusion_model.adaln_t_table.fill_(0.05)
        raw.diffusion_model.rope.inv_freq.fill_(0.1)
    return comfy.model_patcher.ModelPatcher(raw, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))


def synthetic_assets(tmp_path):
    torch.manual_seed(414)
    rank = 2
    ic = {
        "transformer.token_refiner.refiner_blocks.0.attn.to_q.lora_A.weight": torch.full((rank, 32), 0.12),
        "transformer.token_refiner.refiner_blocks.0.attn.to_q.lora_B.weight": torch.full((32, rank), 0.12),
        "transformer.transformer_blocks.0.attn.to_v.lora_A.weight": torch.full((rank, 32), 0.08),
        "transformer.transformer_blocks.0.attn.to_v.lora_B.weight": torch.full((32, rank), 0.08),
    }
    hf = {
        "transformer.transformer_blocks.1.attn.to_q.lora_A.weight": torch.full((rank, 32), 0.03),
        "transformer.transformer_blocks.1.attn.to_q.lora_B.weight": torch.full((32, rank), 0.03),
    }
    for prefix in ("time_embedder", "endpoint_time_embedder"):
        for index, width, height in ((1, 256, 5), (2, 5, 4)):
            hf[f"transformer.{prefix}.linear_{index}.lora_A.weight"] = torch.randn(rank, width) * 0.03
            hf[f"transformer.{prefix}.linear_{index}.lora_B.weight"] = torch.randn(height, rank) * 0.03
    source = {
        "time_embedder.linear_1.weight": torch.randn(5, 256) * 0.08,
        "time_embedder.linear_1.bias": torch.randn(5) * 0.08,
        "time_embedder.linear_2.weight": torch.randn(4, 5) * 0.3,
        "time_embedder.linear_2.bias": torch.randn(4) * 0.08,
    }
    for block in range(2):
        prefix = f"transformer_blocks.{block}.adaln_proj.linear"
        source[prefix + ".weight"] = torch.randn(3 * 6 * 32, 4) * 0.2
        source[prefix + ".bias"] = torch.randn(3 * 6 * 32) * 0.03
    source["norm_out.linear.weight"] = torch.randn(2 * 32, 4) * 0.2
    source["norm_out.linear.bias"] = torch.randn(2 * 32) * 0.03
    lms = {}
    for block in range(2):
        prefix = f"diffusion_model.blocks.{block}.adaln_proj.linear"
        lms[prefix + ".lora_A.weight"] = torch.full((1, 8), 0.1)
        lms[prefix + ".lora_B.weight"] = torch.full((3 * 6 * 32, 1), 0.01)
    paths = {name: tmp_path / f"{name}.safetensors" for name in ("ic", "hf", "lms", "basis", "source", "silence")}
    save_file(ic, str(paths["ic"]))
    save_file(hf, str(paths["hf"]), metadata={"hyperflow": "true", "hyperflow_gate": "0.25", "lora_rank": "2", "lora_alpha": "2"})
    save_file(lms, str(paths["lms"]))
    save_file(source, str(paths["source"]))
    save_file({"diffusion_model.adaln_t_table": torch.full((1025, 8), 0.4)}, str(paths["basis"]))
    save_file({"audio_latents": torch.zeros(2, 32, 207, dtype=torch.bfloat16)}, str(paths["silence"]))
    return paths


class TinyClip:
    def tokenize(self, prompt, **kwargs):
        assert "<Video 1>" in prompt
        assert kwargs["minimax_ref_items"]
        return prompt

    def encode_from_tokens_scheduled(self, tokens):
        # Width differs from hidden size so native H3 must run its token refiner.
        return [[torch.linspace(-1, 1, 48).reshape(1, 3, 16), {}]]


class TinyVideoVAE:
    def decode_tiled(self, video, **kwargs):
        assert video.shape == (1, 24, 2, 2, 2)
        return torch.full((1, 5, 32, 32, 3), 0.5)


@pytest.mark.parametrize("preexisting_sampling_patch", [False, True], ids=["clean", "patched"])
def test_real_native_sampling_with_official_silence_and_hyperflow_collision(tmp_path, monkeypatch, preexisting_sampling_patch):
    monkeypatch.setattr(timing, "_BLOCK_COUNT", 2)
    paths = synthetic_assets(tmp_path)
    node.ic_paths.register_paths()
    for category in (node.ic_paths.SILENCE, node.ic_paths.REFERENCE, node.ic_paths.TIMESTEPS, "diffusion_models"):
        monkeypatch.setitem(node.ic_paths.folder_paths.folder_names_and_paths, category, ([str(tmp_path)], {".safetensors"}))
    monkeypatch.setattr(runtime, "_path", lambda name: str(paths[name]))
    monkeypatch.setattr(node.MiniMaxH3LatentUpscaleWithModel, "execute", lambda model, latent, width, height: (latent,))
    model = tiny_h3()
    if preexisting_sampling_patch:
        model = runtime.MiniMaxH3SigmaShift.execute(model, 5.0, 2.0)[0]
        model.model_options["transformer_options"]["vts_test_preserved_option"] = "preserved"
    dm = model.model.diffusion_model
    original_sampling = model.get_model_object("model_sampling")
    original_object_patches = dict(model.object_patches)
    token_layer = dm.token_refiner.blocks[0].attn.qkv_proj
    token_results = []
    token_handle = token_layer.register_forward_hook(lambda module, args, result: token_results.append(result.detach().clone()))
    original_token = token_layer.weight.detach().clone()
    original_forward = dict(token_layer.__dict__)
    model_options = dict(model.model_options.get("transformer_options", {}))
    seen_after_draft = []
    original_reference = runtime._reference
    def observe_draft(*args, **kwargs):
        # Reference preparation runs after the real draft and before IC changes sampling.
        seen_after_draft.append(model.model.model_sampling)
        assert model.model.model_sampling is original_sampling
        return original_reference(*args, **kwargs)
    monkeypatch.setattr(runtime, "_reference", observe_draft)

    def assert_incoming_configuration():
        assert model.model.model_sampling is original_sampling
        assert model.object_patches.keys() == original_object_patches.keys()
        for key, value in original_object_patches.items():
            assert model.object_patches[key] is value
        assert model.model_options.get("transformer_options", {}) == model_options
    torch.manual_seed(31)
    video = torch.randn(1, 24, 2, 2, 2) * 0.1
    audio = torch.randn(1, 32, 2, 8) * 0.1
    initial = {"samples": NestedTensor((video, audio)), "source_tag": "unchanged"}
    initial_video, initial_audio = video.clone(), audio.clone()
    positive = [[torch.linspace(-1, 1, 48).reshape(1, 3, 16), {}]]
    custom = torch.tensor([0.0005, 0.0])
    provider = timing.prepare_timestep_data(custom, str(paths["hf"]), str(paths["source"]), str(tmp_path / "timecache"))
    assert not torch.equal(provider.projection(0, 0, "target"), provider.projection(0, 0, "reference"))
    inputs = dict(model=model, positive=positive, negative=positive, latent_image=initial,
                  sampler=comfy.samplers.sampler_object("euler"), sigmas=torch.tensor([0.8, 0.4, 0.0]),
                  split_step=1, seed=41, cfg=1.0, upscale_and_refine=True,
                  clip=TinyClip(), video_vae=TinyVideoVAE(), upscale_model=object(), upscale_width=32,
                  upscale_height=32, ic_lora="ic", hyperflow_lora="hf", lms_lora="lms",
                  silence_path=str(paths["silence"]), timestep_source=str(paths["source"]),
                  timestep_cache=str(tmp_path / "timecache"), canonical_basis_path=str(paths["basis"]),
                  refinement_sigma_schedule=node._SCHEDULE[2], refine_sigmas=custom)
    try:
        outputs = []
        for acceleration in node._ACCEL:
            token_results.clear()
            draft, result = node.VTSMiniMaxH3SplitSamplerIC().sample(**inputs, additional_ic_acceleration=acceleration)
            assert len(token_results) >= 2
            assert not torch.equal(token_results[0], token_results[-1])
            assert result["samples"].tensors[1] is draft["samples"].tensors[1]
            assert torch.isfinite(result["samples"].tensors[0]).all()
            assert not torch.equal(result["samples"].tensors[0], draft["samples"].tensors[0])
            outputs.append(result["samples"].tensors[0].clone())
            assert_incoming_configuration()
            assert ("forward" in token_layer.__dict__) == ("forward" in original_forward)
            assert ("comfy_force_forward" in token_layer.__dict__) == ("comfy_force_forward" in original_forward)
            torch.testing.assert_close(token_layer.weight, original_token, rtol=0, atol=0)
        assert not torch.equal(outputs[0], outputs[1])
        assert seen_after_draft == [original_sampling, original_sampling]
        torch.testing.assert_close(video, initial_video, rtol=0, atol=0)
        torch.testing.assert_close(audio, initial_audio, rtol=0, atol=0)
        # A fresh normal first pass still works after both refinement modes.
        again, alias = node.VTSMiniMaxH3SplitSamplerIC().sample(**{**inputs, "upscale_and_refine": False})
        assert again is alias and torch.isfinite(again["samples"].tensors[0]).all()
        assert_incoming_configuration()
    finally:
        token_handle.remove()
        comfy.model_management.unload_all_models()
