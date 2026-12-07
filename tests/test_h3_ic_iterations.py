"""CPU-only IC iteration and fixed-reference regression tests."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import sys
import unittest

import torch
from comfy.cli_args import args
args.cpu = True
from comfy.nested_tensor import NestedTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "vtsUtils"))
import vts_h3_ic as runtime
import VTS_H3ICRefine as source_node
import VTS_H3SplitSamplerIC as split_node
from vts_audio_nodes import disk_audio_node


def latent():
    return {"samples": NestedTensor((torch.ones(1, 24, 2, 2, 2), torch.ones(1, 32, 2, 9)))}


class IterationTests(unittest.TestCase):
    def test_actual_helper_fixed_reference_and_passes(self):
        for supplied in (False, True):
            for iterations in (1, 3):
                with self.subTest(supplied=supplied, iterations=iterations):
                    draft = latent()
                    original_video = draft["samples"].tensors[0].clone()
                    original_audio = draft["samples"].tensors[1].clone()
                    frames = torch.full((5, 32, 32, 3), 0.25)
                    decode = mock.Mock(return_value=frames)
                    vae = SimpleNamespace(decode_tiled=decode)
                    dm = SimpleNamespace(blocks=[], token_refiner=SimpleNamespace(blocks=[]))
                    base = SimpleNamespace(model_sampling=object(), diffusion_model=dm)
                    model = SimpleNamespace(model=base, object_patches={}, object_patches_backup={},
                                            model_options={"transformer_options": {}})
                    initial_sampling = base.model_sampling
                    projection = SimpleNamespace(set_step=mock.Mock(), curve_states=[])
                    prepare_reference = mock.Mock(return_value=([[torch.ones(1), {}]],))
                    conditioning = mock.Mock(side_effect=lambda cond, values: cond)
                    calls, contexts, noise_seeds = [], [], []
                    @contextmanager
                    def adapters(*a):
                        contexts.append("enter")
                        yield
                        contexts.append("exit")
                    def sample(model, noise, cfg, sampler, sigmas, positive, negative, samples, **kwargs):
                        calls.append((samples.tensors[0].clone(), samples.tensors[1].clone(), kwargs["seed"], positive))
                        samples.tensors[1].add_(99)
                        kwargs["callback"](0, None, None, 2)
                        return NestedTensor((samples.tensors[0] + 1, samples.tensors[1]))
                    with (
                        mock.patch.object(runtime.MiniMaxH3SigmaShift, "execute", return_value=(model,)),
                        mock.patch.object(runtime.MiniMaxH3ReferenceToVideo, "execute", prepare_reference),
                        mock.patch.object(runtime.node_helpers, "conditioning_set_values", conditioning),
                        mock.patch.object(runtime, "prepare_timestep_data", return_value=SimpleNamespace(cache_hit=True)),
                        mock.patch.object(runtime, "ICProjectionHooks", return_value=projection),
                        mock.patch.object(runtime, "_path", side_effect=lambda x: x),
                        mock.patch.object(runtime, "_load_adapter",
                                          return_value=({}, {"lora_alpha": "1", "lora_rank": "1"})),
                        mock.patch.object(runtime, "_diffusers_pairs", return_value={}),
                        mock.patch.object(runtime, "diffusers_hooks", return_value=[]),
                        mock.patch.object(runtime, "patcher_adapters", adapters),
                        mock.patch.object(runtime.comfy.sample, "prepare_noise",
                                          side_effect=lambda samples, seed, *a: (noise_seeds.append(seed) or NestedTensor(tuple(torch.zeros_like(x) for x in samples.tensors)))),
                        mock.patch.object(runtime.comfy.sample, "sample_custom", side_effect=sample),
                        mock.patch.object(runtime.comfy.samplers, "sampler_object", return_value=object()),
                        mock.patch.object(runtime.latent_preview, "prepare_callback", return_value=lambda *a: None),
                    ):
                        result = runtime.refine(
                            model, draft, draft, object(), vae, "", "hf", "", 0, 0,
                            split_node._ACCEL[0], torch.tensor([0.7, 0.3, 0.0]), 42, "", "", "", "cache", "",
                            audio_mode=runtime.AUDIO_MODES[1], iterations=iterations,
                            reference_frames=frames if supplied else None)
                    self.assertEqual(decode.call_count, 0 if supplied else 1)
                    self.assertEqual(prepare_reference.call_count, 1)
                    self.assertIs(prepare_reference.call_args.kwargs["ref_videos"]["ref_video_1"], frames)
                    self.assertEqual(conditioning.call_count, 1)
                    self.assertIs(conditioning.call_args.args[1]["minimax_refs"][0]["latent"],
                                  draft["samples"].tensors[0])
                    self.assertEqual(contexts, ["enter", "exit"])
                    self.assertEqual(projection.set_step.call_args_list,
                                     [call for _ in range(iterations) for call in (mock.call(0), mock.call(1))])
                    self.assertEqual(len(calls), iterations)
                    self.assertEqual(noise_seeds, [42] * iterations)
                    for index, (video, audio, seed, cond) in enumerate(calls):
                        self.assertTrue(torch.equal(video, original_video + index))
                        self.assertTrue(torch.equal(audio, original_audio))
                        self.assertEqual(seed, 42)
                        self.assertIs(cond, calls[0][3])
                    self.assertTrue(torch.equal(draft["samples"].tensors[0], original_video))
                    self.assertTrue(torch.equal(draft["samples"].tensors[1], original_audio))
                    self.assertTrue(torch.equal(result["samples"].tensors[0], original_video + iterations))
                    self.assertTrue(torch.equal(result["samples"].tensors[1], original_audio))
                    self.assertIs(base.model_sampling, initial_sampling)

    def test_feedback_reuses_adapter_context_and_cleans_up_on_failure(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                draft = latent()
                dm = SimpleNamespace(blocks=[], token_refiner=SimpleNamespace(blocks=[]))
                base = SimpleNamespace(model_sampling=object(), diffusion_model=dm)
                model = SimpleNamespace(model=base, object_patches={}, object_patches_backup={},
                                        model_options={"transformer_options": {}})
                initial_sampling = base.model_sampling
                contexts, refs, samples, noise_seeds = [], [], [], []
                projection = SimpleNamespace(set_step=mock.Mock(), curve_states=[])
                @contextmanager
                def adapters(*args):
                    contexts.append("enter")
                    try:
                        yield
                    finally:
                        contexts.append("exit")
                def reference(clip, vae, ref, width, height, prompt, reference_frames=None):
                    video = ref["samples"].tensors[0]
                    refs.append(video)
                    return video
                def sample(model, noise, cfg, sampler, sigmas, positive, negative, nested, **kwargs):
                    samples.append((float(positive.flatten()[0]), float(nested.tensors[0].flatten()[0]), kwargs["seed"]))
                    nested.tensors[0].add_(1)
                    return nested
                def feedback(video):
                    if fail:
                        raise ValueError("feedback failed")
                    ref = {"samples": NestedTensor((video.clone(), draft["samples"].tensors[1]))}
                    return ref, torch.zeros(5, 32, 32, 3)
                with (
                    mock.patch.object(runtime.MiniMaxH3SigmaShift, "execute", return_value=(model,)),
                    mock.patch.object(runtime, "_reference", side_effect=reference),
                    mock.patch.object(runtime, "prepare_timestep_data", return_value=SimpleNamespace(cache_hit=True)),
                    mock.patch.object(runtime, "ICProjectionHooks", return_value=projection),
                    mock.patch.object(runtime, "_path", side_effect=lambda x: x),
                    mock.patch.object(runtime, "_load_adapter", return_value=({}, {"lora_alpha": "1", "lora_rank": "1"})) as load,
                    mock.patch.object(runtime, "_diffusers_pairs", return_value={}),
                    mock.patch.object(runtime, "diffusers_hooks", return_value=[]),
                    mock.patch.object(runtime, "patcher_adapters", adapters),
                    mock.patch.object(runtime.comfy.sample, "prepare_noise", side_effect=lambda x, seed, *a: (noise_seeds.append(seed) or NestedTensor(tuple(torch.zeros_like(t) for t in x.tensors)))),
                    mock.patch.object(runtime.comfy.sample, "sample_custom", side_effect=sample),
                    mock.patch.object(runtime.comfy.samplers, "sampler_object", return_value=object()),
                    mock.patch.object(runtime.latent_preview, "prepare_callback", return_value=lambda *a: None),
                ):
                    def run():
                        seed_values = iter((42, 101, 303))
                        return runtime.refine(model, draft, latent(), object(), object(), "", "hf", "", 0, 0,
                            split_node._ACCEL[0], torch.tensor([0.7, 0]), 42, "", "", "", "cache", "",
                            audio_mode=runtime.AUDIO_MODES[1], iterations=3,
                            reference_frames=torch.zeros(5, 32, 32, 3), feedback=feedback,
                            seed_for_pass=lambda: next(seed_values))
                    if fail:
                        with self.assertRaisesRegex(ValueError, "feedback failed"):
                            run()
                    else:
                        result = run()
                        self.assertEqual(samples, [(1., 1., 42), (2., 2., 101), (3., 3., 303)])
                        self.assertEqual(noise_seeds, [42, 101, 303])
                        self.assertEqual([float(x.flatten()[0]) for x in refs], [1., 2., 3.])
                        self.assertTrue(torch.all(result["samples"].tensors[0] == 4))
                        self.assertEqual(projection.set_step.call_args_list, [mock.call(0)] * 3)
                    self.assertEqual(load.call_count, 1)
                    self.assertEqual(contexts, ["enter", "exit"])
                    self.assertEqual(projection.curve_states, [])
                    self.assertIs(base.model_sampling, initial_sampling)

    def test_node_iteration_inputs_are_last_after_registration(self):
        class RegisteredSource(source_node.VTSMiniMaxH3ICRefine):
            pass
        disk_audio_node(RegisteredSource, prefix="test")
        source = RegisteredSource.INPUT_TYPES()["optional"]
        self.assertEqual(list(source)[-9:], list(source_node.VTSMiniMaxH3ICRefine._STAGE_WIDGETS) + ["randomize_pass_seeds"])
        self.assertNotIn("ic_iterations", source)
        optional = split_node.VTSMiniMaxH3SplitSamplerIC.INPUT_TYPES()["optional"]
        self.assertEqual(list(optional)[-1], "ic_iterations")
        self.assertEqual(optional["ic_iterations"][1]["default"], 1)
        self.assertEqual(optional["ic_iterations"][1]["min"], 1)

    def test_source_node_passes_fixed_padded_reference(self):
        class VideoVAE:
            def encode(self, images):
                return torch.ones(1, 24, 2, 2, 2)

        class AudioVAE:
            audio_sample_rate = 32000
            def encode(self, wave):
                return torch.ones(1, 32, 2, 9)

        captured = []
        def refine(*a, **kw):
            captured.append(kw)
            return a[2]
        frames = torch.arange(3, dtype=torch.float32).reshape(3, 1, 1, 1).expand(-1, 32, 32, 3)
        with (
            mock.patch.object(source_node, "prepare_ic_options",
                              return_value=(torch.tensor([0.5, 0]), "", "", "", "")),
            mock.patch.object(source_node, "refine", side_effect=refine),
        ):
            for iterations in (1, 3):
                _, _, count = source_node.VTSMiniMaxH3ICRefine().execute(
                    model=object(), clip=object(), video_vae=VideoVAE(), audio_vae=AudioVAE(),
                    images=frames, audio={"waveform": torch.ones(1, 2, 100), "sample_rate": 32000},
                    audio_mode="Input Audio", refine_passes=iterations)
                self.assertEqual(count, 3)
            self.assertEqual([call["iterations"] for call in captured], [1, 3])
            for call in captured:
                padded = call["reference_frames"]
                self.assertTrue(torch.equal(padded[:3], frames))
                self.assertTrue(torch.equal(padded[3:], frames[-1:].expand(2, -1, -1, -1)))

    def test_split_node_iterations_and_identity_upscaler(self):
        draft = latent()
        before = draft["samples"].tensors[0].clone()
        seen = []
        def refine(*a, **kw):
            seen.append(kw["iterations"])
            a[2]["samples"].tensors[0].add_(10)
            return a[2]
        with (
            mock.patch.object(split_node.VTSMiniMaxH3SplitSampler.sample, "_vts_latent_original",
                              return_value=(draft, None)),
            mock.patch.object(split_node, "prepare_ic_options",
                              return_value=(torch.tensor([0.5, 0]), "", "", "", "")),
            mock.patch.object(split_node.MiniMaxH3LatentUpscaleWithModel, "execute",
                              side_effect=lambda model, target, width, height: (target,)) as upscale,
            mock.patch.object(split_node, "refine", side_effect=refine),
        ):
            for iterations in (1, 3):
                original, result = split_node.VTSMiniMaxH3SplitSamplerIC().sample(
                    model=object(), positive=[], negative=[], latent_image=latent(), sampler=object(),
                    sigmas=torch.tensor([1, 0]), split_step=1, seed=42, cfg=1,
                    upscale_and_refine=True, clip=object(), video_vae=object(), upscale_model=object(),
                    ic_iterations=iterations)
                self.assertTrue(torch.equal(original["samples"].tensors[0], before))
                self.assertTrue(torch.equal(result["samples"].tensors[0], before + 10))
            self.assertEqual(seen, [1, 3])
            self.assertEqual(upscale.call_count, 2)


if __name__ == "__main__":
    unittest.main()
