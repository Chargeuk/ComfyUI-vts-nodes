import io
import importlib.util
import json
import tempfile
import sys
import unittest
from queue import Queue, Empty
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from merserk_adapter_socket import AdapterSocket

spec = importlib.util.spec_from_file_location('vts_merserk_interpolation_test', Path(__file__).parents[1] / 'py/VTS_MerserkFrameInterpolate.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


temporal = sys.modules[module.VTSMerserkTemporalEnhance.__module__]


class Socket(AdapterSocket):
    instances = []
    cut = False
    fail = False
    def __init__(self, *args, **kwargs):
        self.error_after = 1 if self.fail else None
        self.uploads = []
        super().__init__(*args, **kwargs)

    def send(self, data):
        if not self.cut or isinstance(data, str):
            before = len(self.frames)
            result = super().send(data)
            if len(self.frames) > before:
                self.uploads.append(self.frames[-1])
            return result
        self.data.extend(data)
        if len(self.data) != self.header["bytes"]:
            return
        with Image.open(io.BytesIO(self.data)) as image:
            current = image.copy()
        self.frames.append(current)
        self.uploads.append(current)
        count = 1 if self.header["index"] == 0 else self.multiplier
        for slot in range(count):
            previous = self.frames[-2] if len(self.frames) > 1 else current
            source = previous if slot < self.multiplier / 2 else current
            with io.BytesIO() as buffer:
                source.save(buffer, format="PNG")
                payload = buffer.getvalue()
            self.messages.put(json.dumps(dict(type="enhanced", index=self.sent, bytes=len(payload))))
            self.messages.put(payload)
            self.sent += 1
        self.messages.put(json.dumps(dict(type="frame_done", index=self.header["index"])))


class InterpolationTests(unittest.TestCase):
    def setUp(self):
        Socket.instances, Socket.cut, Socket.fail = [], False, False
        self.node = module.VTSMerserkFrameInterpolate()
        self.frames = torch.rand((3, 64, 96, 4))

    def test_all_multipliers_preserve_originals_and_upload_each_source_once(self):
        for multiplier in (2, 3, 4, 8):
            with self.subTest(multiplier=multiplier), patch.object(temporal, 'connect', Socket):
                output, actual = self.node.interpolate(self.frames, multiplier=multiplier)
                self.assertEqual(tuple(output.shape), ((3 - 1) * multiplier + 1, 64, 96, 4))
                self.assertTrue(torch.equal(output[::multiplier], self.frames))
                self.assertEqual(len(Socket.instances[-1].uploads), 3)
                self.assertEqual(actual, multiplier)
                self.assertTrue(Socket.instances[-1].closed)

    def test_disk_input_and_lossless_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for index in range(3):
                Image.fromarray((self.frames[index].numpy() * 255).round().astype(np.uint8)).save(folder / f'source_{index + 7:06d}.png')
            disk = module.DiskImage(prefix='source', start_sequence=7, number_of_images=3,
                                   output_dir=directory, format='png', image=self.frames)
            for format in ('png', 'webp'):
                with self.subTest(format=format), patch.object(temporal, 'connect', Socket):
                    output, actual = self.node.interpolate(disk, multiplier=3, output_dir=directory,
                                                     prefix='test', start_sequence=11, format=format)
                    self.assertIsInstance(output, module.DiskImage)
                    self.assertEqual(len(output), 7)
                    self.assertEqual(actual, 3)
                    self.assertEqual(len(list(Path(output.output_dir).glob('*.' + format))), 7)
                    self.assertTrue(torch.equal(output[0], disk[0]))

    def test_cut_repeats_local_frames_without_changing_count(self):
        Socket.cut = True
        with patch.object(temporal, 'connect', Socket):
            output, actual = self.node.interpolate(self.frames, multiplier=4)
        self.assertEqual(len(output), 9)
        torch.testing.assert_close(output[1], self.frames[0], atol=1/255, rtol=0)
        torch.testing.assert_close(output[3], self.frames[1], atol=1/255, rtol=0)

    def test_tensor_mode_never_writes_image_files(self):
        original = Image.Image.save
        def save(image, target, *args, **kwargs):
            self.assertTrue(hasattr(target, 'write'))
            return original(image, target, *args, **kwargs)
        with patch.object(temporal, 'connect', Socket), patch.object(Image.Image, 'save', save):
            self.node.interpolate(self.frames)

    def test_partial_output_cleanup_and_connection_close_on_error(self):
        Socket.fail = True
        with tempfile.TemporaryDirectory() as directory, patch.object(temporal, 'connect', Socket):
            with self.assertRaisesRegex(RuntimeError, 'GPU test failure'):
                self.node.interpolate(self.frames, return_type='DiskImage', output_dir=directory)
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertTrue(Socket.instances[-1].closed)

    def test_interrupt_closes_stream_and_removes_partial_output(self):
        checks = 0
        def check():
            nonlocal checks
            checks += 1
            if checks > 6:
                raise RuntimeError('interrupted')
        with tempfile.TemporaryDirectory() as directory, patch.object(temporal, 'connect', Socket), \
             patch.object(temporal.model_management, 'throw_exception_if_processing_interrupted', side_effect=check):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                self.node.interpolate(self.frames, return_type='DiskImage', output_dir=directory)
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertTrue(Socket.instances[-1].closed)

    def test_timeout_check(self):
        with patch.object(temporal.time, 'monotonic', return_value=2):
            with self.assertRaises(TimeoutError):
                temporal.VTSMerserkTemporalEnhance._receive(None, deadline=1)

    def test_single_frame_bypasses_server(self):
        single = self.frames[:1]
        with patch.object(temporal, 'connect', side_effect=AssertionError('server')):
            self.assertIs(self.node.interpolate(single, server_url='offline')[0], single)

    def test_unsafe_prefix_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '[Pp]refix'):
            self.node.interpolate(self.frames, return_type='DiskImage', prefix='../escape')


if __name__ == '__main__':
    unittest.main()
