import importlib.util
import os
import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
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
        self.assertEqual(optional['pre_merserk_start'][1]['default'], 0)
        self.assertEqual(optional['pre_merserk_end'][1]['default'], -1)
        self.assertLess(optional['pre_merserk_start'][1]['min'], -1)
        self.assertLess(optional['pre_merserk_end'][1]['min'], -1)
        self.assertEqual(optional['merserk_direct_disk_write'][1]['default'], False)
        self.assertEqual(optional['merserk_gpu_stabilization'][1]['default'], False)
        self.assertEqual(optional['merserk_gpu_interpolation_motion'][1]['default'], False)
        self.assertEqual(list(optional)[-18:-10], ['merserk_gpu_stabilization', 'merserk_frame_limit', 'merserk_gpu_interpolation_motion', 'settings', 'merserk_downscaling', 'merserk_png_encode_workers', 'merserk_upload_format', 'merserk_upload_chunk_mib'])
        self.assertEqual(optional['merserk_downscaling'][0], ['Downscale Before Send', 'Downscale After Merserk'])
        self.assertEqual(optional['merserk_png_encode_workers'][1]['default'], 2)
        self.assertEqual(optional['merserk_frame_limit'][1]['default'], 10)
        self.assertEqual(optional['merserk_frame_limit'][1]['min'], 0)
        self.assertNotIn('max', optional['merserk_frame_limit'][1])
        self.assertNotIn('gpu_stabilization', NODE.VTSMerserkTemporalEnhance.INPUT_TYPES()['optional'])
        self.assertEqual(optional['merserk_server_url'][1]['default'], 'http://127.0.0.1:7865')
        self.assertEqual(NODE.VTSMerserkTemporalEnhance.INPUT_TYPES()['required']['server_url'][1]['default'], 'http://127.0.0.1:7865')
        self.assertNotIn('merserk_enable_frame_interpolation', optional)
        self.assertEqual(optional['merserk_interpolation_multiplier'][0], [1, 2, 3, 4, 8])

    def test_shared_settings_contract_and_overrides(self):
        with patch.object(NODE.folder_paths, 'get_filename_list', return_value=[]):
            decoder = self.node.INPUT_TYPES()
            settings_node = NODE.VTS_VAEDecodeEnhancedSettings()
            schema = settings_node.INPUT_TYPES()
            specs = {**schema['required'], **schema['optional']}
            self.assertEqual(set(specs), set(NODE.SHARED_SETTINGS))
            self.assertEqual(list(specs)[-3:], ['merserk_png_encode_workers', 'merserk_upload_format', 'merserk_upload_chunk_mib'])
            self.assertEqual(specs['merserk_upload_format'][0], ['PNG', 'Uncompressed'])
            self.assertEqual(specs['merserk_downscaling'][1]['default'], 'Downscale Before Send')
            old_bundle = settings_node.build()[0]
            del old_bundle['merserk_upload_chunk_mib']
            self.assertEqual(NODE._effective_settings({'merserk_upload_chunk_mib': 1.0}, old_bundle)['merserk_upload_chunk_mib'], 0.25)
            del old_bundle['merserk_upload_format']
            self.assertEqual(NODE._effective_settings({'merserk_upload_format': 'Uncompressed'}, old_bundle)['merserk_upload_format'], 'PNG')
            del old_bundle['merserk_png_encode_workers']
            self.assertEqual(NODE._effective_settings({'merserk_png_encode_workers': 8}, old_bundle)['merserk_png_encode_workers'], 2)
            del old_bundle['merserk_downscaling']
            self.assertEqual(NODE._effective_settings({}, old_bundle)['merserk_downscaling'], 'Downscale Before Send')
            del old_bundle['tile_size_x']
            with self.assertRaises(ValueError):
                NODE._effective_settings({}, old_bundle)
            self.assertEqual(decoder['optional']['settings'][0], settings_node.RETURN_TYPES[0])
            self.assertEqual(self.node.RETURN_TYPES[3], settings_node.RETURN_TYPES[0])
            self.assertEqual(self.node.RETURN_TYPES[4], 'IMAGE')
            self.assertIs(NODE.NODE_CLASS_MAPPINGS['VTS VAE Decode Enhanced Settings'], type(settings_node))
            for excluded in ('samples', 'vae', 'relayvsr_model', 'relayvsr_vae', 'relayvsr_seed',
                             'fast_vae_name', 'return_type', 'output_dir', 'prefix', 'start_sequence',
                             'context_samples', 'context_return_type', 'context_output_dir', 'context_prefix',
                             'context_start_sequence'):
                self.assertNotIn(excluded, specs)
            for removed in ('merserk_webp_lossless', 'merserk_num_workers',
                            'merserk_enable_scaling', 'merserk_enable_neural_rendering'):
                self.assertNotIn(removed, decoder['optional'])
            bundle, = settings_node.build(tile_size_x=0, tile_size_y=0, temporal_size=0,
                                          relayvsr_detail=0, enable_merserk=True,
                                          merserk_sizing_mode='None', merserk_nr_style='Default',
                                          merserk_interpolation_multiplier=1, quality=101,
                                          merserk_server_url='http://master:7865',
                                          latent_device_policy='CPU', latent_device='cpu', merserk_png_encode_workers=2049, merserk_upload_format='Uncompressed', merserk_upload_chunk_mib=1.0)
        seen = []
        def enhance(images, **options):
            seen.append(options)
            return (images,)
        with patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance', side_effect=enhance):
            for seed, model in ((11, object()), (22, object())):
                result = self.node.decode(self.vae, {'samples': self.z[:, :, :1]},
                    tile_size_x=32, relayvsr_seed=seed, relayvsr_model=model,
                    relayvsr_detail=0.9, enable_merserk=False, settings=bundle,
                    merserk_sizing_mode='Scale to Min', merserk_server_url='http://local:7865', merserk_png_encode_workers=1,
                    return_type='Tensor')
                self.assertEqual(len(result), 5)
                self.assertEqual(result[3], bundle)
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(item['_png_encode_workers'] == 2049 for item in seen))
        self.assertTrue(all(item['_upload_format'] == 'Uncompressed' for item in seen))
        self.assertTrue(all(item['_upload_chunk_mib'] == 1.0 for item in seen))
        self.assertTrue(all(item['server_url'] == 'http://master:7865' for item in seen))
        self.assertTrue(all(not item['enable_scaling'] and item['enable_neural_rendering'] for item in seen))
        self.assertTrue(all(not item['enable_frame_interpolation'] for item in seen))
        with patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance', side_effect=enhance):
            fallback = self.node.decode(self.vae, {'samples': self.z[:, :, :1]},
                tile_size_x=0, temporal_size=0, enable_merserk=True,
                merserk_sizing_mode='Scale to Min', merserk_nr_style='None', return_type='Tensor')
        self.assertEqual(seen[-1]['_upload_chunk_mib'], 0.25)
        self.assertTrue(seen[-1]['enable_scaling'])
        self.assertFalse(seen[-1]['enable_neural_rendering'])
        self.assertEqual(fallback[3]['merserk_nr_style'], 'None')
        self.assertEqual(fallback[3]['merserk_sizing_mode'], 'Scale to Min')

    def test_multiplier_downscale_selection_and_startup_failure(self):
        seen = []
        def enhance(images, **options):
            seen.append(options)
            return (images,)
        common = dict(tile_size_x=0, temporal_size=0, enable_merserk=True,
                      merserk_sizing_mode='Multiplier', merserk_upscaling_factor=.5, return_type='Tensor')
        with patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance', side_effect=enhance):
            self.node.decode(self.vae, {'samples': self.z[:, :, :1]}, **common)
            self.node.decode(self.vae, {'samples': self.z[:, :, :1]},
                             merserk_downscaling='Downscale After Merserk', **common)
        self.assertFalse(seen[0]['enable_scaling'])
        self.assertTrue(seen[1]['enable_scaling'])
        self.assertTrue(seen[1]['_downscale_after_merserk'])

    def test_shared_settings_apply_before_latent_materialization(self):
        bundle, = NODE.VTS_VAEDecodeEnhancedSettings().build(
            tile_size_x=0, temporal_size=0, latent_device_policy='CPU', latent_device='cpu')
        latent_module = sys.modules[NODE.disk_latent_node.__module__]
        calls = []
        def materialize(value, policy, device, memo):
            calls.append((policy, device))
            return value
        with patch.object(latent_module, 'materialize_latents', side_effect=materialize):
            result = self.node.decode(self.vae, {'samples': self.z[:, :, :1]}, settings=bundle,
                                      latent_device_policy='Specified', latent_device='cuda:1')
        self.assertEqual(calls, [('CPU', 'cpu')])
        self.assertEqual(result[3]['latent_device_policy'], 'CPU')
        self.assertEqual(result[3]['latent_device'], 'cpu')

    def test_linked_settings_keep_seed_models_and_output_local(self):
        bundle, = NODE.VTS_VAEDecodeEnhancedSettings().build(
            tile_size_x=0, tile_size_y=0, temporal_size=0, relayvsr_detail=0.5,
            format='png', num_workers=1)
        calls = []
        class Sampler:
            def sample(self, model, seed, *args, **kwargs):
                calls.append((model, seed))
                return ('sampled',)
        class Conditioning:
            @staticmethod
            def execute(model, images):
                return ('positive', 'latent')
        class Decode:
            @staticmethod
            def execute(vae, sampled, images, detail):
                calls.append((vae, detail))
                return (images,)
        fake_nodes = types.ModuleType('nodes')
        fake_nodes.KSampler = Sampler
        fake_wan = types.ModuleType('comfy_extras.nodes_wan')
        fake_wan.RelayVSRConditioning, fake_wan.VSRDecode = Conditioning, Decode
        models, vaes = [object(), object()], [object(), object()]
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                'nodes': fake_nodes, 'comfy_extras.nodes_wan': fake_wan}):
            first = NODE.VTS_VAEDecodeEnhanced().decode(self.vae, {'samples': self.z[:, :, :1]},
                settings=bundle, relayvsr_model=models[0], relayvsr_vae=vaes[0], relayvsr_seed=11,
                return_type='Tensor', relayvsr_detail=0)
            second = NODE.VTS_VAEDecodeEnhanced().decode(self.vae, {'samples': self.z[:, :, :1]},
                settings=first[3], relayvsr_model=models[1], relayvsr_vae=vaes[1], relayvsr_seed=22,
                return_type='DiskImage', output_dir=directory, prefix='other', start_sequence=7,
                relayvsr_detail=0)
            self.assertIsInstance(first[0], torch.Tensor)
            self.assertIsInstance(second[0], NODE.DiskImage)
            self.assertEqual(second[0].prefix, 'other')
            self.assertEqual(second[0].start_sequence, 7)
            self.assertEqual(first[3], bundle)
            self.assertEqual(second[3], bundle)
        self.assertEqual(calls, [(models[0], 11), (vaes[0], 0.5), (models[1], 22), (vaes[1], 0.5)])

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
                    output, _, _, _, _ = self.node.decode(vae, {'samples': self.z}, fast_vae_name='fast',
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

    def test_gpu_stabilization_is_forwarded_to_merserk(self):
        with patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance', side_effect=lambda images, **kw: (images,)) as enhance:
            self.node.decode(self.vae, {'samples': self.z}, tile_size_x=0, tile_size_y=0,
                             temporal_size=0, enable_merserk=True, merserk_gpu_stabilization=True, merserk_frame_limit=2, merserk_gpu_interpolation_motion=True,
                             return_type='Tensor')
        self.assertTrue(enhance.call_args.kwargs['gpu_stabilization'])
        self.assertTrue(enhance.call_args.kwargs['gpu_interpolation_motion'])
        self.assertEqual(enhance.call_args.kwargs['frame_limit'], 2)

    def test_merserk_multiplier_scaling_only_enlarges_in_enhanced(self):
        cases = (
            ({'merserk_sizing_mode': 'Multiplier', 'merserk_upscaling_factor': 0.5}, False),
            ({'merserk_sizing_mode': 'Multiplier', 'merserk_upscaling_factor': 1.0}, False),
            ({'merserk_sizing_mode': 'Multiplier'}, False),
            ({'merserk_sizing_mode': 'Multiplier', 'merserk_upscaling_factor': 2.0}, True),
            ({'merserk_sizing_mode': 'Scale to Min', 'merserk_upscaling_factor': 0.5}, True),
            ({'merserk_sizing_mode': 'None', 'merserk_upscaling_factor': 2.0}, False),
            ({}, True),
        )
        for options, scaling in cases:
            with self.subTest(options=options), patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance',
                                                            side_effect=lambda images, **kw: (images,)) as enhance:
                images, _, actual, _, _ = self.node.decode(self.vae, {'samples': self.z[:, :, :1]},
                    tile_size_x=0, temporal_size=0, enable_merserk=True,
                    merserk_nr_style='None', merserk_interpolation_multiplier=2,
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
        self.assertIn('Values below 1 downscale only with Downscale After Merserk', enhanced['tooltip'])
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
            images, context, actual, _, _ = self.node.decode(self.vae, {'samples': self.z},
                tile_size_x=0, temporal_size=0, relayvsr_model=object(), relayvsr_detail=0,
                enable_merserk=True, merserk_interpolation_multiplier=2, return_type='Tensor')
        self.assertEqual(len(images), (NODE._pixel_frames(17) - 1) * 2 + 1)
        self.assertEqual(actual, 2)
        self.assertIsNone(context)

    def test_streamed_disk_output_keeps_lossless_selected_context_and_cleans_stage(self):
        fixture_spec = importlib.util.spec_from_file_location('vts_stream_socket_fixture',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        socket = fixture.Socket
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = self.z[:, :, :7]
        source = self.vae.decode(z).reshape(-1, 64, 96, 3)
        quantized = (source * 255).round() / 255
        interpolated = torch.stack([quantized[0], *[frame for frame in quantized[1:] for _ in range(2)]])
        original_save = Image.Image.save
        for selection, expected in (('Merserk — original frames', quantized[-5:]),
                                    ('Merserk — interpolated frames', interpolated[-5:])):
            with self.subTest(selection=selection), tempfile.TemporaryDirectory() as directory:
                socket.instances=[]; socket.bad_index=False; socket.error_after=None; socket.recovery_failures=1
                sentinel=Path(directory)/'unrelated.txt'; sentinel.write_text('keep')
                captured=[]; written_before_upload_completed=[]
                def encode(images):
                    captured.append(images.clone())
                    return torch.zeros(1,24,NODE._steps_for_frames(len(images)),4,6)
                def save(image, target, *args, **kwargs):
                    result=original_save(image,target,*args,**kwargs)
                    if isinstance(target, Path) and target.suffix == '.jpg':
                        written_before_upload_completed.append(len(socket.instances[-1].frames) < len(source))
                    return result
                original_empty = torch.empty
                def empty(*args, **kwargs):
                    shape = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
                    if tuple(shape) == (43, 64, 96, 3):
                        raise AssertionError('whole output allocation')
                    return original_empty(*args, **kwargs)
                with patch.object(merserk,'connect',socket), patch.object(self.vae,'encode',side_effect=encode), \
                     patch.object(torch,'empty',side_effect=empty), \
                     patch.object(NODE,'save_images',side_effect=AssertionError('bulk save')), \
                     patch.object(NODE.DiskImage,'materialize',side_effect=AssertionError('disk materialize')), \
                     patch.object(NODE,'resolve_list_mapped_output_identity',return_value=('mapped_list_000001',7)), \
                     patch.object(Image.Image,'save',save):
                    result, context, actual, _, _ = self.node.decode(self.vae, {'samples':z}, tile_size_x=0,
                        temporal_size=0, enable_merserk=True, merserk_sizing_mode='None',
                        merserk_interpolation_multiplier=2, merserk_num_workers=3,
                        context_source=selection, context_length='5', return_type='DiskImage',
                        output_dir=directory, prefix='mapped', start_sequence=7, format='jpg',
                        quality=40, num_workers=0)
                self.assertEqual((len(result),actual,context['frame_count']),(43,2,5))
                self.assertEqual(result.output_dir,directory)
                self.assertEqual(result.prefix,'mapped_list_000001')
                self.assertEqual(result.start_sequence,7)
                self.assertEqual(len(list(Path(directory).glob('mapped_list_000001_*.jpg'))),43)
                self.assertTrue(any(written_before_upload_completed))
                self.assertTrue(torch.allclose(captured[0],expected,atol=1e-6))
                self.assertEqual(sentinel.read_text(),'keep')
                self.assertFalse(list(Path(directory).glob('sequence-*')))
                self.assertIn(os.path.join(directory,r'mapped_list_000001_\d{6}\.jpg'),NODE.DiskImage._saved_images)

    def test_direct_disk_toggle_routes_mapped_output_and_selected_context(self):
        fixture_spec = importlib.util.spec_from_file_location('vts_direct_socket_fixture',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        socket = fixture.DirectSocket
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = self.z[:, :, :7]
        source = self.vae.decode(z).reshape(-1, 64, 96, 3)
        quantized = (source * 255).round() / 255
        interpolated = torch.stack([quantized[0], *[frame for frame in quantized[1:] for _ in range(2)]])
        cases = (('Merserk — original frames', 'webp', 101, [34, 36, 38, 40, 42], quantized[-5:]),
                 ('Merserk — interpolated frames', 'jpg', 40, [38, 39, 40, 41, 42], interpolated[-5:]))
        for selection, fmt, quality, indices, expected in cases:
            with self.subTest(selection=selection), tempfile.TemporaryDirectory() as directory:
                socket.instances = []
                socket.mismatch = socket.wrong_order = socket.missing_output = False
                captured = []
                def encode(images):
                    captured.append(images.clone())
                    return torch.zeros(1, 24, NODE._steps_for_frames(len(images)), 4, 6)
                with patch.object(merserk, 'connect', socket), patch.object(merserk, '_windows_path', str), \
                     patch.object(self.vae, 'encode', side_effect=encode), \
                     patch.object(NODE, 'resolve_list_mapped_output_identity', return_value=('mapped_list_000001', 7)):
                    result, context, actual, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0,
                        temporal_size=0, enable_merserk=True, merserk_direct_disk_write=True,
                        merserk_sizing_mode='None', merserk_interpolation_multiplier=2,
                        context_source=selection, context_length='5', return_type='DiskImage',
                        output_dir=directory, prefix='mapped', start_sequence=3, format=fmt,
                        quality=quality, compression_level=3, num_workers=0)
                self.assertEqual(len(socket.instances), 1)
                setup = socket.instances[0].setup
                self.assertEqual(setup['version'], 3)
                direct = setup['direct_output']
                self.assertEqual((direct['prefix'], direct['start_sequence'], direct['format'],
                                  direct['quality'], direct['compression_level'], direct['tail_indices']),
                                 ('mapped_list_000001', 7, fmt, quality, 3, indices))
                self.assertEqual((result.output_dir, result.prefix, result.start_sequence, len(result), actual),
                                 (directory, 'mapped_list_000001', 7, 43, 2))
                self.assertEqual(context['frame_count'], 5)
                self.assertTrue(torch.allclose(captured[0], expected, atol=1e-6))
                self.assertEqual({path.name for path in Path(directory).iterdir()},
                                 {f'mapped_list_000001_{number:06d}.{fmt}' for number in range(7, 50)})

    def test_unavailable_frame_generation_retries_same_direct_server_without_upload(self):
        fixture_spec = importlib.util.spec_from_file_location('vts_retry_socket_fixture',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        class StartupSocket(fixture.DirectSocket):
            instances = []
            def send(self, data):
                if isinstance(data, str):
                    import json
                    value = json.loads(data)
                    if value.get('type') == 'direct_confirm' and len(self.instances) == 1:
                        self.messages.put(json.dumps(dict(type='error', message='DLSS Frame Generation is unavailable: test')))
                        return
                return super().send(data)
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = self.z[:, :, :7]
        expected = (self.vae.decode(z).reshape(-1, 64, 96, 3) * 255).round() / 255
        captured = []
        def encode(images):
            captured.append(images.clone())
            return torch.zeros(1, 24, NODE._steps_for_frames(len(images)), 4, 6)
        with tempfile.TemporaryDirectory() as directory, patch.object(merserk, 'connect', StartupSocket), \
             patch.object(merserk, '_windows_path', str), patch.object(self.vae, 'encode', side_effect=encode):
            result, context, actual, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0,
                temporal_size=0, enable_merserk=True, merserk_direct_disk_write=True,
                merserk_server_url='http://configured-host:7865', merserk_sizing_mode='None',
                merserk_interpolation_multiplier=2, merserk_gpu_interpolation_motion=True, context_source='Merserk — interpolated frames',
                context_length='5', return_type='DiskImage', output_dir=directory, format='png', num_workers=0)
            self.assertEqual(len(StartupSocket.instances), 2)
            first, second = StartupSocket.instances
            self.assertEqual(first.frames, [])
            self.assertTrue(first.setup['enable_frame_interpolation'])
            self.assertIs(first.setup['gpu_interpolation_motion'], True)
            self.assertFalse(second.setup['enable_frame_interpolation'])
            self.assertNotIn('gpu_interpolation_motion', second.setup)
            self.assertTrue(second.setup['enable_neural_rendering'])
            self.assertEqual(second.setup['direct_output']['tail_indices'], [17, 18, 19, 20, 21])
            self.assertEqual((len(result), actual, context['frame_count']), (22, 1, 5))
            self.assertTrue(torch.allclose(captured[0], expected[-5:], atol=1e-6))

    def test_legacy_frame_generation_startup_retries_before_upload(self):
        fixture_spec = importlib.util.spec_from_file_location('vts_legacy_retry_fixture',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        class StartupSocket(fixture.Socket):
            instances = []
            def __init__(self, *args, **kwargs):
                self.url = args[0]
                super().__init__(*args, **kwargs)
            def send(self, data):
                if isinstance(data, str):
                    import json
                    value = json.loads(data)
                    if value.get('version') == 2 and len(self.instances) == 1:
                        self.setup = value
                        self.messages.put(json.dumps(dict(type='error', message='DLSS Frame Generation is unavailable: test')))
                        return
                return super().send(data)
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = self.z[:, :, :2]
        with patch.object(merserk, 'connect', StartupSocket):
            result, _, actual, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0,
                temporal_size=0, enable_merserk=True, merserk_server_url='http://configured-host:7865',
                merserk_sizing_mode='None', merserk_interpolation_multiplier=2, return_type='Tensor')
        first, second = StartupSocket.instances
        self.assertEqual(first.frames, [])
        self.assertEqual((first.setup['version'], second.setup['version']), (2, 1))
        self.assertEqual(first.url, second.url)
        self.assertIn('configured-host:7865', first.url)
        self.assertEqual((len(result), actual), (5, 1))

    def test_startup_connection_failure_preserves_tensor_and_streams_disk_context(self):
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = self.z[:, :, :7]
        expected = self.vae.decode(z).reshape(-1, 64, 96, 3)
        for storage, selection in (('Tensor', 'Merserk — original frames'),
                                   ('DiskImage', 'Merserk — interpolated frames')):
            with self.subTest(storage=storage), tempfile.TemporaryDirectory() as directory:
                captured = []
                def encode(images):
                    captured.append(images.clone())
                    return torch.zeros(1, 24, NODE._steps_for_frames(len(images)), 4, 6)
                with patch.object(merserk, 'connect', side_effect=OSError('offline')) as connect, \
                     patch.object(merserk, '_windows_path', str), patch.object(self.vae, 'encode', side_effect=encode), \
                     patch.object(NODE, 'save_images', side_effect=AssertionError('bulk disk save')):
                    result, context, actual, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0,
                        temporal_size=0, enable_merserk=True, merserk_direct_disk_write=True,
                        merserk_server_url='http://configured-host:7865', merserk_sizing_mode='None',
                        merserk_interpolation_multiplier=2, context_source=selection, context_length='5',
                        return_type=storage, output_dir=directory, format='png', num_workers=0)
                self.assertEqual(actual, 1)
                self.assertEqual(context['frame_count'], 5)
                self.assertEqual(len(result), 22)
                self.assertTrue(torch.allclose(captured[0], expected[-5:], atol=1e-6))
                self.assertTrue(all('configured-host:7865' in call.args[0] for call in connect.call_args_list))
                if storage == 'DiskImage':
                    self.assertEqual(len(list(Path(directory).glob('*.png'))), 22)
                    self.assertFalse(list(Path(directory).glob('vts-direct-*')))
                else:
                    self.assertTrue(torch.equal(result, expected))

    def test_server_startup_error_continues_with_unmodified_frames(self):
        fixture_spec = importlib.util.spec_from_file_location('vts_startup_error_fixture',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        class StartupSocket(fixture.Socket):
            instances = []
            def send(self, data):
                if isinstance(data, str):
                    import json
                    value = json.loads(data)
                    if 'version' in value:
                        self.setup = value
                        self.messages.put(json.dumps(dict(type='error', message='Neural renderer failed to start\ndetails')))
                        return
                return super().send(data)
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = self.z[:, :, :2]
        expected = self.vae.decode(z).reshape(-1, 64, 96, 3)
        with patch.object(merserk, 'connect', StartupSocket):
            result, _, actual, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0,
                temporal_size=0, enable_merserk=True, merserk_sizing_mode='None', return_type='Tensor')
        self.assertEqual(len(StartupSocket.instances), 1)
        self.assertEqual(StartupSocket.instances[0].frames, [])
        self.assertEqual(actual, 1)
        self.assertTrue(torch.equal(result, expected))

    def test_readiness_timeout_falls_back_before_upload(self):
        fixture_spec = importlib.util.spec_from_file_location('vts_timeout_fixture',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        fixture.Socket.instances = []
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = self.z[:, :, :1]
        expected = self.vae.decode(z).reshape(-1, 64, 96, 3)
        with patch.object(merserk, 'connect', fixture.Socket), \
             patch.object(NODE.VTSMerserkTemporalEnhance, '_ready', side_effect=TimeoutError('deadline')):
            result, _, actual, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0,
                temporal_size=0, enable_merserk=True, merserk_sizing_mode='None', return_type='Tensor')
        self.assertEqual(fixture.Socket.instances[0].frames, [])
        self.assertEqual(actual, 1)
        self.assertTrue(torch.equal(result, expected))

    def test_malformed_server_url_falls_back_but_post_upload_errors_propagate(self):
        z = self.z[:, :, :1]
        result, _, actual, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0,
            enable_merserk=True, merserk_server_url='not a URL', merserk_sizing_mode='None',
            return_type='Tensor')
        self.assertEqual((len(result), actual), (1, 1))
        with patch.object(NODE.VTSMerserkTemporalEnhance, 'enhance', side_effect=RuntimeError('post-upload protocol error')):
            with self.assertRaisesRegex(RuntimeError, 'post-upload'):
                self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0,
                    enable_merserk=True, return_type='Tensor')

    def test_streamed_passthrough_retains_float_context_and_literal_output_path(self):
        merserk=sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z=self.z[:, :, :7]
        source=self.vae.decode(z).reshape(-1,64,96,3)
        captured=[]
        def encode(images):
            captured.append(images.clone())
            return torch.zeros(1,24,NODE._steps_for_frames(len(images)),4,6)
        with tempfile.TemporaryDirectory() as directory:
            output_dir=str(Path(directory)/'$VTS_STREAM_LITERAL'/'~')
            with patch.object(merserk,'connect',side_effect=AssertionError('offline pass-through')), \
                 patch.object(self.vae,'encode',side_effect=encode), \
                 patch.object(NODE,'save_images',side_effect=AssertionError('bulk save')):
                result, context, actual, _, _ = self.node.decode(self.vae, {'samples':z}, tile_size_x=0,
                    temporal_size=0, enable_merserk=True, merserk_sizing_mode='None',
                    merserk_nr_style='None', context_source='Merserk — original frames',
                    context_length='5', return_type='DiskImage', output_dir=output_dir,
                    prefix='passthrough', format='png', num_workers=0)
            self.assertEqual(actual,1)
            self.assertEqual(context['frame_count'],5)
            self.assertTrue(torch.equal(captured[0],source[-5:]))
            with Image.open(Path(output_dir)/'passthrough_000000.png') as image:
                actual_pixels=torch.from_numpy(__import__('numpy').array(image))
            expected_pixels=(source[0].clamp(0,1)*255).to(torch.uint8)
            self.assertTrue(torch.equal(actual_pixels,expected_pixels))
            self.assertEqual(result.output_dir,output_dir)
            self.assertFalse(list(Path(output_dir).glob('sequence-*')))

    def test_streamed_disk_context_failure_does_not_publish(self):
        fixture_spec = importlib.util.spec_from_file_location('vts_stream_socket_failure',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec); fixture_spec.loader.exec_module(fixture)
        socket=fixture.Socket
        socket.instances=[]; socket.bad_index=False; socket.error_after=None; socket.recovery_failures=0
        merserk=sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        with tempfile.TemporaryDirectory() as directory:
            sentinel=Path(directory)/'unrelated.txt'; sentinel.write_text('keep')
            with patch.object(merserk,'connect',socket), patch.object(self.vae,'encode',side_effect=RuntimeError('context failure')):
                with self.assertRaisesRegex(RuntimeError,'context failure'):
                    self.node.decode(self.vae, {'samples':self.z[:, :, :7]}, tile_size_x=0, temporal_size=0,
                        enable_merserk=True, merserk_sizing_mode='None', context_source='Merserk — original frames',
                        context_length='5', return_type='DiskImage', output_dir=directory, format='png', num_workers=0)
            self.assertEqual([p.name for p in Path(directory).iterdir()],['unrelated.txt'])
            self.assertEqual(sentinel.read_text(),'keep')

    def test_streamed_disk_webp_quality_matches_enhanced_output_settings(self):
        merserk=sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        original_save=Image.Image.save
        for quality, lossless in ((101,True),(80,False)):
            with self.subTest(quality=quality), tempfile.TemporaryDirectory() as directory:
                flags=[]
                def save(image,target,*args,**kwargs):
                    if isinstance(target,Path) and target.suffix=='.webp': flags.append(kwargs.get('lossless'))
                    return original_save(image,target,*args,**kwargs)
                with patch.object(merserk,'connect',side_effect=AssertionError('offline path')), \
                     patch.object(Image.Image,'save',save), \
                     patch.object(NODE,'save_images',side_effect=AssertionError('bulk save')):
                    result, _, _, _, _ = self.node.decode(self.vae, {'samples':self.z[:, :, :1]}, tile_size_x=0,
                        temporal_size=0, enable_merserk=True, merserk_sizing_mode='None',
                        merserk_nr_style='None', return_type='DiskImage', output_dir=directory,
                        format='webp', quality=quality, compression_level=3, num_workers=0)
                self.assertEqual(flags,[lossless])
                self.assertTrue((Path(directory)/f'{result.prefix}_{result.start_sequence:06d}.webp').is_file())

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
            result, context, actual, _, pre = self.node.decode(self.vae, {'samples': self.z}, tile_size_x=0,
                temporal_size=0, relayvsr_model=object(), relayvsr_vae=object(), relayvsr_seed=42, relayvsr_detail=0.5,
                context_source='Decoded frames (before RelayVSR)', context_length='22', return_type='Tensor')
        self.assertEqual([entry[0] for entry in calls], ['conditioning', 'sampler', 'decode'])
        self.assertTrue(torch.equal(calls[0][1], calls[2][2]))
        self.assertTrue(torch.allclose(result, calls[0][1] + 0.1))
        self.assertTrue(torch.equal(pre, result))
        self.assertEqual(pre.data_ptr(), result.data_ptr())
        self.assertEqual(calls[1][1][1:6], (42, 1, 1.0, 'euler', 'simple'))
        self.assertEqual(context['frame_count'], 22)
        self.assertEqual(actual, 1)

    def test_pre_merserk_ranges_and_source_isolation(self):
        z = self.z[:, :, :2]
        final, _, _, _, pre = self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0)
        self.assertTrue(torch.equal(pre, final))
        self.assertEqual(pre.data_ptr(), final.data_ptr())
        _, _, _, _, selected = self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0,
            pre_merserk_start=1, pre_merserk_end=999)
        self.assertTrue(torch.equal(selected, final[1:]))
        self.assertNotEqual(selected.untyped_storage().data_ptr(), final.untyped_storage().data_ptr())
        for start, end in ((-len(final) - 1, -1), (len(final), -1), (0, -len(final) - 1), (1.5, -1), (0, True)):
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, 'frame range'):
                self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0,
                                 pre_merserk_start=start, pre_merserk_end=end)

    def test_pre_merserk_negative_and_wrap_ranges_for_tensor_and_disk(self):
        z = self.z[:, :, :2]
        final, _, _, _, _ = self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0)
        cases = ((-1, -1, [4]), (4, 1, [4, 0, 1]), (2, -2, [2, 3]), (-2, 1, [3, 4, 0, 1]))
        for start, end, indices in cases:
            with self.subTest(start=start, end=end), tempfile.TemporaryDirectory() as directory:
                _, _, _, _, tensor = self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0,
                    pre_merserk_start=start, pre_merserk_end=end)
                self.assertTrue(torch.equal(tensor, final[indices]))
                self.assertNotEqual(tensor.untyped_storage().data_ptr(), final.untyped_storage().data_ptr())
                _, _, _, _, disk = self.node.decode(self.vae, {'samples': z}, tile_size_x=0, temporal_size=0,
                    pre_merserk_start=start, pre_merserk_end=end, pre_merserk_return_type='DiskImage',
                    pre_merserk_output_dir=directory, pre_merserk_prefix='selected',
                    pre_merserk_start_sequence=7, pre_merserk_format='png', pre_merserk_num_workers=0)
                expected = (final[indices].clamp(0, 1) * 255).to(torch.uint8).float() / 255
                self.assertTrue(torch.equal(disk.materialize(), expected))
                self.assertEqual(sorted(p.name for p in Path(directory).glob('selected_*.png')),
                                 [f'selected_{7 + i:06d}.png' for i in range(len(indices))])

    def test_pre_merserk_prepared_observer_orders_wrapped_indices(self):
        controls = dict(return_type='Tensor', output_dir='./tmp/images', prefix='test', start_sequence=0,
                        format='png', quality=95, compression_level=3, num_workers=0)
        capture = NODE._PreparedCapture(5, 3, 1, controls)
        try:
            for index in (0, 3, 1, 4, 2):
                with Image.new('RGB', (2, 2), (index * 10, 0, 0)) as frame:
                    capture.observe(index, frame)
            result = capture.finish()
        finally:
            capture.close()
        self.assertEqual([round(float(frame[0, 0, 0]) * 255) for frame in result], [30, 40, 0, 10])

    def test_pre_merserk_disk_outputs_reject_overlapping_filenames(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'filenames overlap'):
                self.node.decode(self.vae, {'samples': self.z[:, :, :2]}, tile_size_x=0, temporal_size=0,
                    return_type='DiskImage', output_dir=directory, prefix='same', start_sequence=2, format='png',
                    pre_merserk_return_type='DiskImage', pre_merserk_output_dir=directory,
                    pre_merserk_prefix='same', pre_merserk_start_sequence=3, pre_merserk_format='png')
            self.assertFalse(list(Path(directory).iterdir()))

    def test_pre_merserk_disk_retry_replaces_incomplete_staging(self):
        with tempfile.TemporaryDirectory() as directory:
            controls = dict(return_type='DiskImage', output_dir=directory, prefix='retry', start_sequence=9,
                            format='png', quality=95, compression_level=3, num_workers=2)
            capture = NODE._PreparedCapture(2, 0, -1, controls)
            stage_pattern = os.path.join(capture.stage.name, r'retry_\d{6}\.png')
            try:
                capture.observe(0, torch.full((2, 2, 3), 0.2))
                capture.reset()
                capture.observe(1, torch.full((2, 2, 3), 0.8))
                capture.observe(0, torch.full((2, 2, 3), 0.4))
                capture.observe(0, torch.full((2, 2, 3), 0.6))
                result = capture.finish()
            finally:
                capture.close()
            values = result.materialize()
            self.assertNotIn(stage_pattern, NODE.DiskImage._saved_images)
            self.assertIn(os.path.join(directory, r'retry_\d{6}\.png'), NODE.DiskImage._saved_images)
            self.assertEqual((result.start_sequence, len(result)), (9, 2))
            self.assertAlmostEqual(float(values[0, 0, 0, 0]), 0.4, places=2)
            self.assertAlmostEqual(float(values[1, 0, 0, 0]), 0.8, places=2)
            self.assertFalse(list(Path(directory).glob('vts-pre-merserk-*')))

    def test_pre_merserk_matches_actual_upload_and_disk_sequence(self):
        import numpy as np
        fixture_spec = importlib.util.spec_from_file_location('vts_pre_capture_socket_fixture',
            Path(__file__).with_name('test_merserk_temporal.py'))
        fixture = importlib.util.module_from_spec(fixture_spec)
        fixture_spec.loader.exec_module(fixture)
        socket = fixture.Socket
        merserk = sys.modules[NODE.VTSMerserkTemporalEnhance.__module__]
        z = torch.rand(1, 24, 2, 8, 12)
        source = self.vae.decode(z).reshape(-1, 128, 192, 3)
        for after, disk in ((False, False), (False, True), (True, False)):
            with self.subTest(after=after, disk=disk), tempfile.TemporaryDirectory() as directory:
                socket.instances=[]; socket.bad_index=False; socket.error_after=None; socket.recovery_failures=0
                socket.ready_fields = {'downscale_after_merserk': True} if after else {}
                with patch.object(merserk, 'connect', socket):
                    final, _, actual, _, pre = self.node.decode(self.vae, {'samples': z}, tile_size_x=0,
                        temporal_size=0, enable_merserk=True, merserk_sizing_mode='Scale to Min',
                        merserk_smallMaxSize=64, merserk_largeMaxSize=64, merserk_scale_type='large',
                        merserk_crop='center', merserk_downscaling=('Downscale After Merserk' if after else 'Downscale Before Send'),
                        pre_merserk_start=1, pre_merserk_end=3,
                        pre_merserk_return_type=('DiskImage' if disk else 'Tensor'),
                        pre_merserk_output_dir=directory, pre_merserk_prefix='prepared',
                        pre_merserk_start_sequence=7, pre_merserk_format='png', pre_merserk_num_workers=0,
                        return_type='Tensor')
                uploaded = socket.instances[-1].frames
                expected = torch.stack([torch.from_numpy(np.array(frame, dtype=np.float32) / 255) for frame in uploaded[1:4]])
                if disk:
                    self.assertIsInstance(pre, NODE.DiskImage)
                    self.assertEqual((pre.start_sequence, pre.number_of_images), (7, 3))
                    self.assertEqual(sorted(path.name for path in Path(directory).glob('prepared_*.png')),
                                     ['prepared_000007.png', 'prepared_000008.png', 'prepared_000009.png'])
                    self.assertFalse(list(Path(directory).glob('vts-pre-merserk-*')))
                    self.assertTrue(torch.equal(pre.materialize(), expected))
                else:
                    self.assertTrue(torch.equal(pre, expected))
                self.assertEqual(tuple(expected.shape[1:3]), (128, 192) if after else (64, 64))
                self.assertEqual((len(final), actual), (len(source), 1))
                self.assertTrue(torch.equal(source, self.vae.decode(z).reshape_as(source)))

    def test_provided_context_copies_tail_and_does_not_encode(self):
        provided = torch.rand(1, 24, 17, 4, 6)
        with patch.object(self.vae, 'encode', side_effect=AssertionError('unexpected encoding')):
            _, context, _, _, _ = self.node.decode(self.vae, {'samples': self.z}, tile_size_x=0, temporal_size=0,
                context_samples={'samples': provided}, context_source='Provided context samples',
                context_length='22', return_type='Tensor')
        self.assertTrue(torch.equal(context['video'], provided[:, :, 10:]))
        self.assertEqual(context['frame_count'], 22)


if __name__ == '__main__':
    unittest.main()
