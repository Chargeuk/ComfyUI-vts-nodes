import base64
import io
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from merserk_adapter_socket import AdapterSocket

NODE_PATH = Path(__file__).parents[1] / 'py' / 'VTS_MerserkEnhance.py'
SPEC = importlib.util.spec_from_file_location('merserk_sizing_tests_node', NODE_PATH)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


temporal = sys.modules[module.VTSMerserkTemporalEnhance.__module__]


class RecordingSocket(AdapterSocket):
    instances = []
    calls = []
    def send(self, data):
        before = len(self.frames)
        super().send(data)
        if len(self.frames) > before:
            self.calls.append((self.frames[-1], self.setup.copy()))


class MerserkSizingTests(unittest.TestCase):
    def setUp(self):
        self.node = module.VTSMerserkEnhance()
        self.image = torch.rand(1, 120, 240, 3)
        RecordingSocket.calls = []
        RecordingSocket.instances = []
        RecordingSocket.error_after = None

    def run_node(self, **kwargs):
        options = dict(sizing_mode='Scale to Min', smallMaxSize=180, largeMaxSize=360)
        options.update(kwargs)
        return self.node.enhance(self.image, **options)[0]

    def test_bypass_preserves_exact_tensor_without_server_or_sizing_validation(self):
        with patch.object(temporal, 'connect', side_effect=AssertionError('network')):
            result = self.run_node(enable_scaling=False, enable_neural_rendering=False,
                                   server_url='offline', smallMaxSize=0, iterations=0)
        self.assertIs(result, self.image)

    def test_local_downscale_is_lanczos_and_works_offline(self):
        with patch.object(temporal, 'connect', side_effect=AssertionError('network')):
            result = self.run_node(enable_neural_rendering=False, server_url='offline',
                                   smallMaxSize=60, largeMaxSize=120, iterations=0)
        original = Image.fromarray((self.image[0].numpy()*255).round().astype(np.uint8))
        expected = np.array(original.resize((120, 60), Image.Resampling.LANCZOS)) / 255
        np.testing.assert_allclose(result[0].numpy(), expected, atol=1e-7)

    def test_scaling_only_uses_vsr_and_ignores_neural_settings(self):
        with patch.object(temporal, 'connect', RecordingSocket):
            result = self.run_node(enable_neural_rendering=False, iterations=0, vsr_quality='High')
        source, params = RecordingSocket.calls[0]
        self.assertEqual(source.size, (240, 120))
        self.assertFalse(params['enable_neural_rendering'])
        self.assertEqual((params['vsr_quality'], params['target_width'], params['target_height']), (3, 360, 180))
        self.assertEqual(tuple(result.shape), (1, 180, 360, 3))

    def test_neural_only_keeps_original_odd_dimensions(self):
        self.image = torch.rand(1, 121, 241, 4)
        with patch.object(temporal, 'connect', RecordingSocket):
            result = self.run_node(enable_scaling=False, iterations=3)
        params = RecordingSocket.calls[0][1]
        self.assertEqual((params['target_width'], params['target_height']), (241, 121))
        self.assertNotIn('upscaling_factor', params)
        self.assertEqual(params['independent_iterations'], 3)
        self.assertEqual(result.shape, self.image.shape)

    def test_downscale_then_neural_sends_small_image_at_one_x(self):
        with patch.object(temporal, 'connect', RecordingSocket):
            self.run_node(smallMaxSize=80, largeMaxSize=160, iterations=2)
        source, params = RecordingSocket.calls[0]
        self.assertEqual(source.size, (160, 80))
        self.assertNotIn('upscaling_factor', params)
        self.assertEqual(params['independent_iterations'], 2)

    def test_center_crop_happens_before_direction_choice(self):
        with patch.object(temporal, 'connect', RecordingSocket):
            self.run_node(smallMaxSize=180, largeMaxSize=180, crop='center',
                          scale_type='large', enable_neural_rendering=False)
        source, params = RecordingSocket.calls[0]
        self.assertEqual(source.size, (120, 120))
        self.assertFalse(params['enable_neural_rendering'])

    def test_mixed_axis_resize_shrinks_locally_and_enlarges_with_vsr(self):
        with patch.object(temporal, 'connect', RecordingSocket):
            result = self.run_node(smallMaxSize=180, largeMaxSize=180, crop='disabled',
                                   scale_type='large', enable_neural_rendering=False)
        self.assertEqual(tuple(result.shape), (1, 180, 180, 3))
        self.assertEqual(RecordingSocket.calls[0][0].size, (180,120))
        self.assertFalse(RecordingSocket.calls[0][1]['enable_neural_rendering'])

    def test_no_size_change_does_not_contact_server(self):
        with patch.object(temporal, 'connect', side_effect=AssertionError('network')):
            result = self.run_node(smallMaxSize=120, largeMaxSize=240, enable_neural_rendering=False)
        self.assertTrue(torch.equal(result, self.image))

    def test_reversed_limits_and_odd_targets(self):
        with patch.object(temporal, 'connect', RecordingSocket):
            result = self.run_node(smallMaxSize=333, largeMaxSize=181, divisible_by=1, scale_type='large')
        self.assertEqual(tuple(result.shape), (1, 181, 333, 3))
        self.assertEqual(RecordingSocket.calls[0][1]['vsr_quality'], 4)

    def test_old_api_prompt_uses_multiplier(self):
        with patch.object(temporal, 'connect', RecordingSocket):
            result = self.node.enhance(self.image, upscaling_factor='2')[0]
        self.assertEqual(tuple(result.shape), (1, 240, 480, 3))
        self.assertNotIn('upscaling_factor', RecordingSocket.calls[0][1])

    def test_neural_controls_and_both_loops_are_sent_in_one_request(self):
        with patch.object(temporal, 'connect', RecordingSocket):
            self.run_node(iterations=3, nr_passes=2, vsr_quality='High', nr_color_strength=.7,
                          tone_preservation=.4, face_skin_protection=.2, grain_preservation=.3)
        self.assertEqual(len(RecordingSocket.calls), 1)
        source, params = RecordingSocket.calls[0]
        self.assertEqual(source.size, (240,120))
        self.assertEqual(params['independent_iterations'], 3)
        self.assertEqual(params['vsr_quality'], 3)
        self.assertTrue(params['enable_neural_rendering'])
        for key, value in dict(nr_passes=2, nr_color_strength=.7, tone_preservation=.4,
                               face_skin_protection=.2, grain_preservation=.3).items():
            self.assertEqual(params['parameters'][key], value)
        self.assertFalse(set(params['parameters']) & {'nr_preset','dlss_model_preset','dlss_quality','backend'})

    def test_node_only_exposes_supported_controls(self):
        inputs = self.node.INPUT_TYPES()
        widgets = inputs['required'] | inputs['optional']
        self.assertFalse(set(widgets) & {'nr_preset','dlss_model_preset','dlss_quality','backend','mask_feather'})
        self.assertEqual(widgets['nr_passes'][1]['max'],4)
        self.assertEqual(widgets['iterations'][1]['default'],1)

    def test_local_disk_output_saves_only_final_image(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(temporal, 'connect', side_effect=AssertionError('network')):
            result = self.run_node(smallMaxSize=60, largeMaxSize=120, enable_neural_rendering=False,
                                   return_type='DiskImage', output_dir=directory)
            self.assertIsInstance(result, module.DiskImage)
            self.assertEqual(len(list(Path(result.output_dir).glob('*.png'))), 1)
            self.assertEqual(tuple(result[0].shape), (60, 120, 3))
            self.assertIs(self.node.enhance(result, enable_scaling=False, enable_neural_rendering=False,
                                           return_type='DiskImage')[0], result)

    def test_invalid_zero_size_is_actionable(self):
        with self.assertRaisesRegex(ValueError, 'zero dimension'):
            self.run_node(smallMaxSize=1, largeMaxSize=2, divisible_by=64)


if __name__ == '__main__':
    unittest.main()
