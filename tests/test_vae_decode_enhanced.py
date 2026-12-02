import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args
args.cpu = True

PATH = Path(__file__).parents[1] / 'py' / 'VTS_VAEDecodeEnhanced.py'
SPEC = importlib.util.spec_from_file_location('vts_enhanced_test', PATH)
NODE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NODE)


class FakeH3:
    def __init__(self):
        self.calls = []
        self.first_stage_model = self

    def spacial_compression_decode(self):
        return 16

    def temporal_compression_decode(self):
        return 4

    def decode_output_shape(self, shape):
        return (shape[0], 3, NODE._pixel_frames(shape[2]), shape[3] * 16, shape[4] * 16)

    def decode(self, z):
        self.calls.append(tuple(z.shape))
        frames = []
        for i in range(z.shape[2]):
            frame = z[:, :3, i].movedim(1, -1).repeat_interleave(16, 1).repeat_interleave(16, 2)
            frames.extend([frame] * (1 if i % 5 == 0 else 4))
        return torch.stack(frames, 1)

    def encode(self, frames):
        return torch.zeros(1, 24, NODE._steps_for_frames(len(frames)), frames.shape[1] // 16, frames.shape[2] // 16)


class EnhancedTests(unittest.TestCase):
    def setUp(self):
        self.vae = FakeH3()
        self.z = torch.rand(1, 24, 17, 4, 6)
        self.node = NODE.VTS_VAEDecodeEnhanced()
        self.stop = patch.object(NODE.model_management, 'throw_exception_if_processing_interrupted')
        self.stop.start()
        self.addCleanup(self.stop.stop)

    def test_widget_contract(self):
        with patch.object(NODE.folder_paths, 'get_filename_list', return_value=[]):
            spec = self.node.INPUT_TYPES()
        for name in ('tile_size_x', 'tile_size_y', 'temporal_size'):
            self.assertEqual(spec['required'][name][1]['min'], 0)
        optional = spec['optional']
        self.assertNotIn('color_ref', optional)
        for name in ('relayvsr_model', 'relayvsr_vae', 'relayvsr_seed', 'relayvsr_detail'):
            self.assertIn(name, optional)
        self.assertNotIn('merserk_enable_frame_interpolation', optional)
        self.assertEqual(optional['merserk_interpolation_multiplier'][0], [1, 2, 3, 4, 8])

    def test_spatial_and_temporal_switches_and_exact_assembly(self):
        expected = self.vae.decode(self.z).reshape(-1, 64, 96, 3)
        for x, y, t, expected_calls in ((0, 32, 0, 1), (96, 64, 56, 1),
                                         (48, 32, 0, 2), (0, 0, 17, 2), (48, 32, 17, 2)):
            with self.subTest(x=x, y=y, t=t):
                self.vae.calls.clear()
                output = NODE._decode_tiles(self.vae, self.z, self.vae.decode, x, y, 16, t, 0)
                self.assertTrue(torch.allclose(output, expected, atol=1e-6))
                if expected_calls == 1:
                    self.assertEqual(len(self.vae.calls), 1)
                    self.assertEqual(self.vae.calls[0], tuple(self.z.shape))
                else:
                    self.assertGreater(len(self.vae.calls), 1)
                if t == 17:
                    self.assertTrue(all(shape[2] <= 15 for shape in self.vae.calls))

    def test_generic_causal_zero_overlap_keeps_frame_count_and_order(self):
        class CausalVAE:
            upscale_ratio = (lambda n: 4 * n - 3, 1, 1)
            def __init__(self):
                self.calls = []
            def spacial_compression_decode(self):
                return 1
            def decode(self, z):
                self.calls.append(z.shape[2])
                frames = []
                for i in range(z.shape[2]):
                    frame = z[:, :3, i].movedim(1, -1)
                    frames.extend([frame] * (1 if i == 0 else 4))
                return torch.stack(frames, 1)
        vae = CausalVAE()
        z = torch.arange(4, dtype=torch.float32).reshape(1, 1, 4, 1, 1).repeat(1, 3, 1, 1, 1)
        expected = vae.decode(z).reshape(-1, 1, 1, 3)
        vae.calls.clear()
        actual = NODE._decode_tiles(vae, z, vae.decode, 0, 0, 0, 4, 0)
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(len(actual), 13)
        self.assertEqual(vae.calls, [1, 2, 2, 2])

    def test_short_h3_temporal_tiles_do_not_repeat_whole_clip(self):
        z = self.z[:, :, :7]
        expected = self.vae.decode(z).reshape(-1, 64, 96, 3)
        for fast in (False, True):
            with self.subTest(fast=fast):
                self.vae.calls.clear()
                actual = NODE._decode_tiles(self.vae, z, self.vae.decode, 0, 0, 0, 17, 8, fast=fast)
                self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
                self.assertEqual(len(self.vae.calls), 2)
                self.assertTrue(all(shape[2] < 7 for shape in self.vae.calls))

    def test_fast_decoder_selected_for_every_tiling_mode(self):
        fake_vae = self.vae
        calls = []
        class Decoder:
            def decode(self, samples, name, keep_loaded, vae=None):
                calls.append((tuple(samples['samples'].shape), name, keep_loaded, vae))
                return (fake_vae.decode(samples['samples']),)
        class Model:
            def to(self, device):
                return self
        model = Model()
        module = types.SimpleNamespace(_fast_vae=lambda path: model)
        old_module = Decoder.__module__
        Decoder.__module__ = 'vts_test_fast_decoder'
        vae = FakeH3()
        vae.spacial_compression_decode = lambda: 8
        expected = fake_vae.decode(self.z).reshape(-1, 64, 96, 3)
        with patch.dict(sys.modules, {'vts_test_fast_decoder': module}), \
             patch.object(NODE, '_fast_decoder_class', return_value=Decoder), \
             patch.object(NODE.folder_paths, 'get_full_path_or_raise', return_value='/fast/model'), \
             patch.object(NODE.os.path, 'getmtime', return_value=1), \
             patch.object(NODE, '_offload_fast_model'):
            for x, y, t in ((0, 0, 0), (48, 32, 0), (0, 0, 17), (48, 32, 17)):
                with self.subTest(x=x, y=y, t=t):
                    calls.clear()
                    output, _, _ = self.node.decode(vae, {'samples': self.z}, fast_vae_name='fast',
                        tile_size_x=x, tile_size_y=y, overlap=16, temporal_size=t,
                        temporal_overlap=8, return_type='Tensor')
                    self.assertTrue(torch.allclose(output, expected, atol=1e-6))
                    self.assertTrue(calls)
                    self.assertTrue(all(name == 'fast' and keep and backend is None
                                        for _, name, keep, backend in calls))
                    if x or t:
                        self.assertGreater(len(calls), 1)
            Decoder.__module__ = old_module

    def test_relay_skip_logs_specific_reasons(self):
        for kwargs, expected in (({'relayvsr_detail': 0, 'relayvsr_model': object(), 'relayvsr_vae': object()}, 'detail is zero'),
                                 ({'relayvsr_detail': 1, 'relayvsr_vae': object()}, 'MODEL is missing'),
                                 ({'relayvsr_detail': 1, 'relayvsr_model': object()}, 'VAE is missing')):
            with self.subTest(expected=expected), patch.object(NODE.LOG, 'info') as info:
                self.node.decode(self.vae, {'samples': self.z}, tile_size_x=0, temporal_size=0,
                                 return_type='Tensor', **kwargs)
                self.assertEqual(info.call_args.args[1], expected)

    def test_forecast_uses_decoder_shape_not_coarse_ratio(self):
        self.vae.upscale_ratio = (lambda t: 4 * t - 3, 16, 16)
        _, _, count, _ = NODE._forecast(self.vae, self.z, False)
        self.assertEqual(count, NODE._pixel_frames(17))
        self.assertNotEqual(count, self.vae.upscale_ratio[0](17))

    def test_merserk_multiplier_scaling_only_enlarges_in_enhanced(self):
        cases = (
            ({'merserk_sizing_mode': 'Multiplier', 'merserk_upscaling_factor': 0.5}, False),
            ({'merserk_sizing_mode': 'Multiplier', 'merserk_upscaling_factor': 1.0}, False),
            ({'merserk_sizing_mode': 'Multiplier'}, False),
            ({'merserk_sizing_mode': 'Multiplier', 'merserk_upscaling_factor': 2.0}, None),
            ({'merserk_sizing_mode': 'Scale to Min', 'merserk_upscaling_factor': 0.5}, None),
            ({'merserk_enable_scaling': False, 'merserk_sizing_mode': 'Multiplier',
              'merserk_upscaling_factor': 2.0}, False),
            ({}, None),
        )
        for options, scaling in cases:
            with self.subTest(options=options), patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance',
                                                            side_effect=lambda images, **kw: (images,)) as enhance:
                images, _, actual = self.node.decode(self.vae, {'samples': self.z[:, :, :1]},
                    tile_size_x=0, temporal_size=0, enable_merserk=True,
                    merserk_enable_neural_rendering=False, merserk_interpolation_multiplier=2,
                    return_type='Tensor', **options)
                passed=enhance.call_args.kwargs
                self.assertEqual(passed.get('enable_scaling'), scaling)
                self.assertFalse(passed['enable_neural_rendering'])
                self.assertTrue(passed['enable_frame_interpolation'])
                self.assertEqual(passed['interpolation_multiplier'], 2)
                self.assertEqual(tuple(images.shape[1:3]), (64, 96))
                self.assertEqual(actual, 1)

    def test_enhanced_scaling_tooltip_does_not_change_standalone(self):
        with patch.object(NODE.folder_paths, 'get_filename_list', return_value=[]):
            enhanced = self.node.INPUT_TYPES()['optional']['merserk_upscaling_factor'][1]
        standalone = NODE.VTSMerserkTemporalEnhance.INPUT_TYPES()['required']['upscaling_factor'][1]
        self.assertIn('1 or below keeps the original size', enhanced['tooltip'])
        self.assertIn('0.5 halves each side', standalone['tooltip'])
        for key in ('default', 'min', 'max', 'step'):
            self.assertEqual(enhanced[key], standalone[key])

    def test_relay_skip_and_merserk_interpolation(self):
        def interpolate(images, **kw):
            self.assertTrue(kw['enable_frame_interpolation'])
            self.assertEqual(kw['interpolation_multiplier'], 2)
            result = torch.stack([images[0], *[f for pair in zip(images[1:], images[1:]) for f in pair]])
            return (result,)
        with patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance', side_effect=interpolate):
            images, context, actual = self.node.decode(self.vae, {'samples': self.z},
                tile_size_x=0, temporal_size=0, relayvsr_model=object(), relayvsr_detail=0,
                enable_merserk=True, merserk_interpolation_multiplier=2, return_type='Tensor')
        self.assertEqual(len(images), (NODE._pixel_frames(17) - 1) * 2 + 1)
        self.assertEqual(actual, 2)
        self.assertIsNone(context)

    def test_relay_calls_installed_pipeline_and_preserves_raw_context(self):
        calls = []
        class Cond:
            @staticmethod
            def execute(model, images):
                calls.append(('conditioning', images.clone()))
                return 'conditioning', {'samples': 'empty'}
        class Sampler:
            def sample(self, *args, **kwargs):
                calls.append(('sampler', args, kwargs))
                return ({'samples': 'sampled'},)
        class Decode:
            @staticmethod
            def execute(vae, samples, images, detail):
                calls.append(('decode', samples, images.clone(), detail))
                return (images + 0.1,)
        import nodes
        import comfy_extras.nodes_wan as wan
        with patch.object(wan, 'RelayVSRConditioning', Cond), patch.object(wan, 'VSRDecode', Decode), patch.object(nodes, 'KSampler', Sampler):
            result, context, actual = self.node.decode(self.vae, {'samples': self.z}, tile_size_x=0,
                temporal_size=0, relayvsr_model=object(), relayvsr_vae=object(), relayvsr_seed=42, relayvsr_detail=0.5,
                context_source='Decoded frames (before RelayVSR)', context_length='22', return_type='Tensor')
        self.assertEqual([entry[0] for entry in calls], ['conditioning', 'sampler', 'decode'])
        self.assertTrue(torch.equal(calls[0][1], calls[2][2]))
        self.assertTrue(torch.allclose(result, calls[0][1] + 0.1))
        self.assertEqual(calls[1][1][1:6], (42, 1, 1.0, 'euler', 'simple'))
        self.assertEqual(context['frame_count'], 22)
        self.assertEqual(actual, 1)

    def test_provided_context_copies_tail_and_does_not_encode(self):
        provided = torch.rand(1, 24, 17, 4, 6)
        with patch.object(self.vae, 'encode', side_effect=AssertionError('unexpected encoding')):
            _, context, _ = self.node.decode(self.vae, {'samples': self.z}, tile_size_x=0, temporal_size=0,
                context_samples={'samples': provided}, context_source='Provided context samples',
                context_length='22', return_type='Tensor')
        self.assertTrue(torch.equal(context['video'], provided[:, :, 10:]))
        self.assertEqual(context['frame_count'], 22)


if __name__ == '__main__':
    unittest.main()
