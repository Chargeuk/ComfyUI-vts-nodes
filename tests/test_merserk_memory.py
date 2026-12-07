
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from merserk_adapter_socket import AdapterSocket

spec = importlib.util.spec_from_file_location('merserk_memory_test_node', Path(__file__).parents[1] / 'py' / 'VTS_MerserkEnhance.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
temporal = sys.modules[module.VTSMerserkTemporalEnhance.__module__]


class MemoryTests(unittest.TestCase):
    def setUp(self):
        AdapterSocket.instances = []
        AdapterSocket.error_after = None
        AdapterSocket.result_fields = {}
        self.node = module.VTSMerserkEnhance()
        self.images = torch.rand(2, 96, 128, 4)

    def test_tensor_transfer_never_creates_image_files_or_temporary_directory(self):
        original = Image.Image.save
        def memory_save(image, target, *args, **kwargs):
            self.assertTrue(hasattr(target, 'write'), str(target))
            return original(image, target, *args, **kwargs)
        with patch.object(temporal, 'connect', AdapterSocket), patch.object(Image.Image, 'save', memory_save), \
             patch.object(temporal.tempfile, 'TemporaryDirectory', side_effect=AssertionError('temporary directory')):
            result, = self.node.enhance(self.images)
        self.assertEqual(result.shape, self.images.shape)
        self.assertEqual(len(AdapterSocket.instances[-1].frames), 2)
        self.assertEqual(AdapterSocket.instances[-1].setup['independent_iterations'], 1)
        self.assertTrue(AdapterSocket.instances[-1].closed)

    def test_disk_output_still_saves_final_frames(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(temporal, 'connect', AdapterSocket):
            result, = self.node.enhance(self.images, return_type='DiskImage', output_dir=folder)
            self.assertEqual(len(list(Path(result.output_dir).glob('*.png'))), 2)
            self.assertEqual(tuple(result[0].shape), (96, 128, 4))

    def test_partial_disk_output_cleanup(self):
        AdapterSocket.error_after = 1
        with tempfile.TemporaryDirectory() as folder, patch.object(temporal, 'connect', AdapterSocket):
            with self.assertRaisesRegex(RuntimeError, 'GPU test failure'):
                self.node.enhance(self.images, return_type='DiskImage', output_dir=folder)
            self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertTrue(AdapterSocket.instances[-1].closed)

    def test_timeout_closes_only_its_sequence(self):
        with patch.object(temporal, 'connect', AdapterSocket), \
             patch.object(temporal.VTSMerserkTemporalEnhance, '_ready', side_effect=TimeoutError('deadline')):
            with self.assertRaises(TimeoutError):
                self.node.enhance(self.images, timeout_seconds=1)
        self.assertTrue(AdapterSocket.instances[-1].closed)

    def test_interruption_closes_only_its_sequence(self):
        calls = 0
        def interrupt():
            nonlocal calls
            calls += 1
            if calls > 5:
                raise RuntimeError('interrupted')
        with tempfile.TemporaryDirectory() as folder, patch.object(temporal, 'connect', AdapterSocket), \
             patch.object(temporal.model_management, 'throw_exception_if_processing_interrupted', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.node.enhance(self.images, return_type='DiskImage', output_dir=folder)
            self.assertEqual(list(Path(folder).iterdir()), [])
        if AdapterSocket.instances:
            self.assertTrue(AdapterSocket.instances[-1].closed)


if __name__ == '__main__':
    unittest.main()
