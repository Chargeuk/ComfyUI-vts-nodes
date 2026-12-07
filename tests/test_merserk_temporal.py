import io
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue, Empty
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

spec=importlib.util.spec_from_file_location('temporal_node_test',Path(__file__).parents[1]/'py/VTS_MerserkTemporalEnhance.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class Socket:
    instances=[]
    bad_index=False
    error_after=None
    recovery_failures=0
    ready_fields={}
    result_fields={}
    scene_cut=False
    def __init__(self,*args,**kwargs):
        self.messages=Queue(); self.frames=[]; self.closed=False; self.header=None
        self.instances.append(self)
        self.fail_recovery = len(self.instances) <= self.recovery_failures
    def __enter__(self): return self
    def __exit__(self,*args): self.close()
    def close(self):
        self.closed=True
        self.messages.put(RuntimeError('closed'))
    def recv(self,timeout=None):
        try: result=self.messages.get(timeout=timeout)
        except Empty: raise TimeoutError()
        if isinstance(result,Exception): raise result
        return result
    def send(self,data):
        if self.closed: raise RuntimeError('closed')
        if isinstance(data,str):
            value=json.loads(data)
            if value.get('version') in (1,2):
                self.setup=value
                self.multiplier=value.get('interpolation_multiplier',1)
                self.output_count=(value['frame_count']-1)*self.multiplier+1
                self.sent=0
                ready = dict(type='ready',version=value['version'],chunk_bytes=module.CHUNK_BYTES,
                    output_count=self.output_count,width=value['target_width'],height=value['target_height'],channels=value['channels'], frame_limit=value['frame_limit'])
                ready.update(self.ready_fields)
                self.messages.put(json.dumps(ready))
            elif value.get('type')=='frame':
                self.header=value; self.data=bytearray()
            elif value.get('type')=='end':
                self.messages.put(json.dumps(dict(type='done',stats={'frames':len(self.frames),'output_frames':self.sent}, **self.result_fields)))
            return
        self.data.extend(data)
        if len(self.data)==self.header['bytes']:
            source = (Image.frombytes('RGBA' if self.setup['channels'] == 4 else 'RGB',
                        (self.setup['width'], self.setup['height']), bytes(self.data))
                      if self.setup.get('input_format') == 'raw' else Image.open(io.BytesIO(self.data)))
            with source as image:
                self.frames.append(image.copy())
                if self.fail_recovery and len(self.frames)==2:
                    self.messages.put(json.dumps(dict(type='error',message='worker died',code='NEURAL_WORKER_RESTARTED'))); return
                if self.error_after is not None and len(self.frames)>self.error_after:
                    self.messages.put(json.dumps(dict(type='error',message='GPU test failure'))); return
                with image.resize((self.setup['target_width'],self.setup['target_height'])) as result,io.BytesIO() as buffer:
                    result.save(buffer,format='PNG'); payload=buffer.getvalue()
            for _ in range(1 if self.header['index']==0 else self.multiplier):
                self.messages.put(json.dumps(dict(type='enhanced',index=99 if self.bad_index else self.sent,bytes=len(payload),
                                                   scene_cut=self.scene_cut)))
                for offset in range(0,len(payload),module.CHUNK_BYTES):
                    self.messages.put(payload[offset:offset+module.CHUNK_BYTES])
                self.sent+=1
            if self.setup['version']==2:
                self.messages.put(json.dumps(dict(type='frame_done',index=self.header['index'], **self.result_fields)))



class TemporalNodeTests(unittest.TestCase):
    def setUp(self):
        Socket.instances=[]; Socket.bad_index=False; Socket.error_after=None; Socket.recovery_failures=0
        Socket.ready_fields={}; Socket.result_fields={}; Socket.scene_cut=False
        self.node=module.VTSMerserkTemporalEnhance()
        self.images=torch.rand(3,96,128,4)
        self.images[...,3]=180/255
        patcher=patch.object(module,'connect',Socket); patcher.start(); self.addCleanup(patcher.stop)
    def test_common_settings_defaults_and_node_contract(self):
        settings = module.merserk_settings({})
        self.assertEqual(settings['server_url'], 'http://127.0.0.1:7865')
        self.assertEqual(settings['frame_limit'], 10)
        self.assertEqual(settings['png_encode_workers'], 2)
        self.assertFalse(module.temporal_options(settings)['_direct_disk_write'])
        inputs = self.node.INPUT_TYPES()
        self.assertEqual(inputs['optional']['merserk_upload_chunk_mib'][1]['default'], .25)
        self.assertEqual(self.node.RETURN_TYPES, ('IMAGE', 'INT'))

    def test_actual_multiplier_and_original_float_pixels(self):
        result, actual = self.node.enhance_with_multiplier(
            self.images, enable_scaling=False, enable_neural_rendering=False,
            enable_frame_interpolation=True, interpolation_multiplier=3, _preserve_originals=True)
        self.assertEqual(actual, 3)
        self.assertTrue(torch.equal(result[::3], self.images))
        bypass, actual = self.node.enhance_with_multiplier(
            self.images, enable_scaling=False, enable_neural_rendering=False)
        self.assertIs(bypass, self.images)
        self.assertEqual(actual, 1)
        with patch.object(self.node, 'enhance', return_value=(torch.empty(4, 1),)):
            with self.assertRaisesRegex(ValueError, 'non-integral'):
                self.node.enhance_with_multiplier(self.images)

    def test_scene_cut_repeats_preserve_float_sources(self):
        Socket.scene_cut = True
        frames = torch.tensor([0.123456, 0.654321], dtype=torch.float32).reshape(2, 1, 1, 1).expand(2, 2, 2, 3).clone()
        for multiplier in (2, 3, 4, 8):
            with self.subTest(multiplier=multiplier):
                result, actual = self.node.enhance_with_multiplier(
                    frames, enable_scaling=False, enable_neural_rendering=False,
                    enable_frame_interpolation=True, interpolation_multiplier=multiplier,
                    _preserve_originals=True)
                self.assertEqual(actual, multiplier)
                for slot in range(1, multiplier):
                    source = 0 if 2 * slot <= multiplier else 1
                    self.assertTrue(torch.equal(result[slot], frames[source]))

    def test_independent_iterations_requires_exact_confirmation(self):
        for ack in (None, True, 1):
            Socket.ready_fields = {'independent_iterations': ack}
            with self.assertRaisesRegex(ValueError, 'did not confirm independent iterations'):
                self.run_node(_independent_iterations=2)
            self.assertEqual(Socket.instances[-1].frames, [])
        Socket.ready_fields = {'independent_iterations': 2}
        self.run_node(_independent_iterations=2)
        self.assertEqual(Socket.instances[-1].setup['independent_iterations'], 2)
        self.assertEqual(Socket.instances[-1].setup['parameters'], {
            'nr_passes': 2, 'nr_style': 'Default', 'nr_intensity': 1.0,
            'local_tone_strength': 1.0, 'local_structure_strength': 1.0,
            'skin_structure_strength': -1.0, 'automatic_mask': False,
            'nr_color_strength': 1.0, 'tone_preservation': 0.0,
            'face_skin_protection': 0.0, 'grain_preservation': 0.0,
        })
        Socket.ready_fields = {}
        self.run_node()
        self.assertNotIn('independent_iterations', Socket.instances[-1].setup)
        self.assertEqual(Socket.instances[-1].setup['parameters']['shimmer_suppression'], .6)

    def test_shared_bundle_projects_only_merserk_options(self):
        with patch.object(self.node, 'enhance', return_value=(self.images,)) as enhance:
            self.node.enhance_with_multiplier(self.images, settings={
                'merserk_nr_style': 'None', 'merserk_sizing_mode': 'None',
                'merserk_interpolation_multiplier': 1, 'merserk_frame_limit': 3,
                'tile_size_x': 777})
        options = enhance.call_args.kwargs
        self.assertFalse(options['enable_neural_rendering'])
        self.assertFalse(options['enable_scaling'])
        self.assertFalse(options['enable_frame_interpolation'])
        self.assertEqual(options['frame_limit'], 3)
        self.assertNotIn('tile_size_x', options)

    def run_node(self,**kwargs):
        params=dict(enable_scaling=False,nr_passes=2,shimmer_suppression=.6)
        params.update(kwargs)
        return self.node.enhance(self.images,**params)[0]
    def test_upload_chunk_negotiation_and_validation(self):
        class ChunkSocket(Socket):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.chunk_lengths = []
            def send(self, data):
                if isinstance(data, bytes):
                    self.chunk_lengths.append(len(data))
                return super().send(data)
        for fmt in ('PNG', 'Uncompressed'):
            with self.subTest(format=fmt), patch.object(module, 'connect', ChunkSocket):
                Socket.ready_fields = {'upload_chunk_bytes': 1049}
                if fmt == 'Uncompressed':
                    Socket.ready_fields['input_format'] = 'raw'
                self.run_node(_upload_format=fmt, _upload_chunk_mib=0.001)
                connection = ChunkSocket.instances[-1]
                self.assertEqual(connection.setup['upload_chunk_bytes'], 1049)
                self.assertTrue(any(n == 1049 for n in connection.chunk_lengths))
                self.assertTrue(all(n <= 1049 for n in connection.chunk_lengths))
                for ack in (None, 1048, True):
                    Socket.ready_fields['upload_chunk_bytes'] = ack
                    with self.assertRaisesRegex(ValueError, 'did not confirm.*upload chunk size'):
                        self.run_node(_upload_format=fmt, _upload_chunk_mib=0.001)
                    self.assertEqual(ChunkSocket.instances[-1].frames, [])
        Socket.ready_fields = {}
        self.run_node()
        self.assertNotIn('upload_chunk_bytes', Socket.instances[-1].setup)
        for value in (float('nan'), float('inf'), 0, 16.001, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'upload chunk size'):
                self.run_node(_upload_chunk_mib=value)

    def test_raw_upload_negotiation_and_pixels(self):
        original_save = Image.Image.save
        def guarded_save(image, *args, **kwargs):
            if module.threading.current_thread().name.startswith('vts-temporal-raw'):
                raise AssertionError('raw upload must not encode PNG')
            return original_save(image, *args, **kwargs)
        class CaptureSocket(Socket):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.payloads = []
            def send(self, data):
                result = super().send(data)
                if isinstance(data, bytes) and len(self.data) == self.header['bytes']:
                    self.payloads.append(bytes(self.data))
                return result
        images = self.images
        for channels in (3, 4):
            with self.subTest(channels=channels):
                self.images = images[..., :channels]
                Socket.ready_fields = {'input_format': 'raw'}
                with patch.object(module, 'connect', CaptureSocket), patch.object(Image.Image, 'save', guarded_save):
                    self.run_node(_upload_format='Uncompressed', _png_encode_workers=1)
                connection = CaptureSocket.instances[-1]
                self.assertEqual(connection.setup['input_format'], 'raw')
                expected = [(frame * 255).round().byte().numpy().tobytes() for frame in self.images]
                self.assertEqual(connection.payloads, expected)
                self.assertTrue(all(len(frame) == 96 * 128 * channels for frame in connection.payloads))
        Socket.ready_fields = {}
        with self.assertRaisesRegex(ValueError, 'does not support uncompressed'):
            self.run_node(_upload_format='Uncompressed')
        self.assertEqual(Socket.instances[-1].frames, [])
        class RejectSocket(Socket):
            def send(self, data):
                if isinstance(data, str) and json.loads(data).get('version') in (1, 2):
                    self.messages.put(json.dumps(dict(type='error', message='Unknown sequence settings. input_format')))
                    return
                return super().send(data)
        with patch.object(module, 'connect', RejectSocket), self.assertRaisesRegex(ValueError, 'rejected uncompressed upload'):
            self.run_node(_upload_format='Uncompressed')
        self.assertEqual(RejectSocket.instances[-1].frames, [])
        class BackendFailureSocket(Socket):
            def send(self, data):
                if isinstance(data, str) and json.loads(data).get('version') in (1, 2):
                    self.messages.put(json.dumps(dict(type='error', message='GPU unavailable')))
                    return
                return super().send(data)
        with patch.object(module, 'connect', BackendFailureSocket), self.assertRaisesRegex(module.MerserkStartupError, 'GPU unavailable'):
            self.run_node(_upload_format='Uncompressed')
        self.run_node()
        self.assertNotIn('input_format', Socket.instances[-1].setup)

    def test_upload_summary_streamed_counts_bytes_and_credits(self):
        class MeasuringSocket(Socket):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.upload_bytes = 0
            def send(self, data):
                if isinstance(data, str):
                    value = json.loads(data)
                    if value.get('type') == 'frame':
                        self.upload_bytes += value['bytes']
                return super().send(data)
        for limit in (0, 2):
            with self.subTest(limit=limit), patch.object(module, 'connect', MeasuringSocket), \
                 patch.object(module.LOG, 'info') as info:
                self.run_node(frame_limit=limit)
                summaries = [call.args for call in info.call_args_list if call.args[0].startswith('Merserk upload complete:')]
                self.assertEqual(len(summaries), 1)
                line = summaries[0][0] % summaries[0][1:]
                self.assertIn(f'mode=streamed frame_limit={limit} frames=3 bytes={MeasuringSocket.instances[-1].upload_bytes}', line)
                self.assertIn(f'credit_count={0 if limit == 0 else 3}', line)
                if limit == 0:
                    self.assertIn('credit_total_s=0.000 credit_max_s=0.000', line)
                self.assertIn('send time includes socket buffering/backpressure', line)

    def test_no_upload_summary_on_startup_send_failure_or_cancel(self):
        class FailingSocket(Socket):
            def send(self, data):
                if isinstance(data, bytes):
                    raise OSError('upload failed')
                return super().send(data)
        class CancelSocket(Socket):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.frame_sent = module.threading.Event()
                self.ready_read = False
            def send(self, data):
                result = super().send(data)
                if isinstance(data, bytes):
                    self.frame_sent.set()
                return result
            def recv(self, timeout=None):
                if self.ready_read:
                    if not self.frame_sent.wait(5):
                        raise AssertionError('first upload did not finish')
                    raise ValueError('receiver cancelled')
                self.ready_read = True
                return super().recv(timeout)
        for kind in ('startup', 'send', 'cancel'):
            with self.subTest(kind=kind), patch.object(module.LOG, 'info') as info:
                Socket.ready_fields = {'frame_limit': None} if kind == 'startup' else {}
                cls = {'startup': Socket, 'send': FailingSocket, 'cancel': CancelSocket}[kind]
                with patch.object(module, 'connect', cls), self.assertRaises((ValueError, OSError, RuntimeError)):
                    self.run_node(frame_limit=1)
                self.assertFalse(any(call.args[0].startswith('Merserk upload complete:') for call in info.call_args_list))
        Socket.ready_fields = {}

    def test_frame_limit_confirmation_and_credits(self):
        class GatedSocket(Socket):
            target = 0
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.gate = module.threading.Event()
                self.headers = 0
                self.ready_read = False
                self.observed = None
            def send(self, data):
                if isinstance(data, str) and json.loads(data).get('type') == 'frame':
                    self.headers += 1
                    if self.headers == self.target:
                        self.gate.set()
                return super().send(data)
            def recv(self, timeout=None):
                if self.ready_read and self.observed is None:
                    if not self.gate.wait(5):
                        raise AssertionError('uploader did not reach its requested frame limit')
                    self.observed = self.headers
                result = super().recv(timeout)
                self.ready_read = True
                return result

        self.images = torch.rand(12, 64, 64, 3)
        for limit in (2, 10, 0, 1000000):
            with self.subTest(limit=limit), patch.object(module, 'connect', GatedSocket):
                GatedSocket.target = min(limit or 12, 12)
                self.run_node(frame_limit=limit)
                connection = GatedSocket.instances[-1]
                self.assertEqual(connection.setup['frame_limit'], limit)
                self.assertEqual(connection.observed, GatedSocket.target)
        self.run_node()
        self.assertEqual(Socket.instances[-1].setup['frame_limit'], 10)

    def test_frame_limit_must_be_confirmed_before_upload(self):
        for response in (None, 2, True, '10'):
            with self.subTest(response=response):
                Socket.ready_fields = {'frame_limit': response}
                with self.assertRaisesRegex(ValueError, 'did not confirm'):
                    self.run_node(frame_limit=10)
                self.assertEqual(Socket.instances[-1].frames, [])
        Socket.ready_fields = {}
        for invalid in (-1, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'non-negative'):
                self.run_node(frame_limit=invalid)

    def test_late_downscale_full_upload_and_acknowledgement(self):
        for interpolation in (False, True):
            with self.subTest(interpolation=interpolation):
                Socket.ready_fields = {'downscale_after_merserk': True}
                observed = []
                result = self.run_node(enable_scaling=True, sizing_mode='Multiplier', upscaling_factor=.5,
                    crop='center', enable_neural_rendering=False, _downscale_after_merserk=True,
                    enable_frame_interpolation=interpolation, _frame_observer=lambda i, frame: observed.append(frame.size))
                socket = Socket.instances[-1]
                self.assertEqual(socket.setup['version'], 2 if interpolation else 1)
                self.assertEqual((socket.setup['width'], socket.setup['height']), (128, 96))
                self.assertEqual((socket.setup['target_width'], socket.setup['target_height']), (64, 48))
                self.assertTrue(socket.setup['downscale_after_merserk'])
                self.assertEqual(socket.setup['downscale_crop'], 'center')
                self.assertTrue(all(frame.size == (128, 96) for frame in socket.frames))
                self.assertEqual(tuple(result.shape[1:3]), (48, 64))
                self.assertTrue(all(size == (64, 48) for size in observed))
        Socket.ready_fields = {}
        with self.assertRaisesRegex(ValueError, 'does not support downscaling'):
            self.run_node(enable_scaling=True, sizing_mode='Multiplier', upscaling_factor=.5,
                          enable_neural_rendering=False, _downscale_after_merserk=True)
        self.assertEqual(Socket.instances[-1].frames, [])

    def test_old_server_rejects_late_settings_without_fallback(self):
        class OldServer(Socket):
            def send(self, data):
                if isinstance(data, str):
                    value = json.loads(data)
                    if value.get('version') in (1, 2):
                        self.setup = value
                        self.messages.put(json.dumps(dict(type='error', message='Unknown sequence settings')))
                        return
                super().send(data)
        with patch.object(module, 'connect', OldServer):
            with self.assertRaisesRegex(RuntimeError, 'requested final downscale:.*Unknown sequence settings'):
                self.run_node(enable_scaling=True, sizing_mode='Multiplier', upscaling_factor=.5,
                              enable_neural_rendering=True, _downscale_after_merserk=True)
            self.assertEqual(OldServer.instances[-1].frames, [])
            with self.assertRaises(module.MerserkStartupError):
                self.run_node(enable_scaling=True, sizing_mode='Multiplier', upscaling_factor=1,
                              enable_neural_rendering=True)

    def test_mixed_axis_upload_before_and_after_merserk(self):
        for late in (False, True):
            with self.subTest(late=late):
                Socket.ready_fields = {'downscale_after_merserk': True} if late else {}
                result = self.run_node(enable_scaling=True, sizing_mode='Scale to Min',
                    smallMaxSize=72, largeMaxSize=160, scale_type='large', crop='disabled',
                    enable_neural_rendering=False, _downscale_after_merserk=late)
                socket = Socket.instances[-1]
                self.assertEqual((socket.setup['target_width'], socket.setup['target_height']), (160, 72))
                self.assertEqual(socket.frames[0].size, (128, 96) if late else (128, 72))
                self.assertEqual(socket.setup.get('downscale_after_merserk'), True if late else None)
                self.assertEqual(socket.setup.get('downscale_crop'), 'disabled' if late else None)
                self.assertEqual(tuple(result.shape[1:3]), (72, 160))

    def test_late_selection_preserves_nonshrinking_behaviour(self):
        self.run_node(enable_scaling=True, sizing_mode='Multiplier', upscaling_factor=2,
                      crop='center', _downscale_after_merserk=True)
        self.assertNotIn('downscale_after_merserk', Socket.instances[-1].setup)
        self.run_node(enable_scaling=True, sizing_mode='Multiplier', upscaling_factor=1,
                      enable_neural_rendering=False, _downscale_after_merserk=True)
        self.assertEqual(len(Socket.instances), 1)

    def test_local_bypass_does_not_connect(self):
        self.run_node(enable_scaling=False, enable_neural_rendering=False, frame_limit=0)
        self.assertEqual(Socket.instances, [])

    def test_console_progress_counts_interpolated_frames_and_waits_for_remote(self):
        class Bar:
            instances=[]
            def __init__(self, **kwargs):
                self.options=kwargs; self.events=[]; self.closed=False
                self.instances.append(self)
            def update(self, n): self.events.append(('update', n))
            def set_description(self, text): self.events.append(('description', text))
            def close(self): self.closed=True
        with patch.object(module, 'tqdm', Bar):
            result=self.run_node(enable_frame_interpolation=True, interpolation_multiplier=3)
        self.assertEqual(len(result), 7)
        bar, = Bar.instances
        self.assertEqual(bar.options, dict(total=7, unit='frame', desc='Merserk (waiting for first frame)'))
        self.assertEqual(bar.events[0:2], [('update', 1), ('description', 'Merserk')])
        self.assertEqual(sum(n for event,n in bar.events if event == 'update'), 7)
        self.assertTrue(bar.closed)

    def test_console_progress_retries_with_fresh_bar_and_closes_on_error(self):
        class Bar:
            instances=[]
            def __init__(self, **kwargs):
                self.options=kwargs; self.count=0; self.closed=False
                self.instances.append(self)
            def update(self, n): self.count+=n
            def set_description(self, text): pass
            def close(self): self.closed=True
        Socket.recovery_failures=1
        with patch.object(module, 'tqdm', Bar):
            self.run_node(enable_frame_interpolation=True, interpolation_multiplier=2)
        self.assertEqual([bar.count for bar in Bar.instances], [1, 5])
        self.assertTrue(all(bar.closed for bar in Bar.instances))
        self.assertTrue(all(bar.options['total'] == 5 for bar in Bar.instances))
        Socket.instances=[]; Socket.recovery_failures=0; Socket.bad_index=True
        with patch.object(module, 'tqdm', Bar), self.assertRaises(ValueError):
            self.run_node()
        self.assertEqual(Bar.instances[-1].count, 0)
        self.assertTrue(Bar.instances[-1].closed)

    def test_console_progress_local_reduction_and_bypass(self):
        class Bar:
            instances=[]
            def __init__(self, **kwargs):
                self.options=kwargs; self.count=0; self.descriptions=[]; self.closed=False
                self.instances.append(self)
            def update(self, n): self.count+=n
            def set_description(self, text): self.descriptions.append(text)
            def close(self): self.closed=True
        with patch.object(module, 'tqdm', Bar):
            self.run_node(enable_neural_rendering=False)
            self.assertFalse(Bar.instances)
            self.run_node(enable_neural_rendering=False, enable_scaling=True,
                          sizing_mode='Multiplier', upscaling_factor=.5)
        bar, = Bar.instances
        self.assertEqual(bar.options['desc'], 'Merserk')
        self.assertEqual(bar.count, 3)
        self.assertFalse(bar.descriptions)
        self.assertTrue(bar.closed)

    def test_worker_failure_replays_all_inputs_and_keeps_only_final_disk_outputs(self):
        Socket.recovery_failures=1
        with tempfile.TemporaryDirectory() as directory:
            result=self.run_node(return_type='DiskImage',output_dir=directory)
            self.assertEqual(len(Socket.instances),2)
            self.assertEqual(len(Socket.instances[-1].frames),3)
            self.assertEqual(len(list(Path(directory).iterdir())),1)
            self.assertEqual(len(list(Path(result.output_dir).glob('*.png'))),3)
            for i,frame in enumerate(Socket.instances[-1].frames):
                np.testing.assert_array_equal(np.asarray(frame),self.images[i].mul(255).round().numpy().astype(np.uint8))

    def test_second_worker_failure_stops_retrying_and_cleans_output(self):
        Socket.recovery_failures=2
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(module.MerserkWorkerRestarted):
                self.run_node(return_type='DiskImage',output_dir=directory)
            self.assertEqual(len(Socket.instances),2)
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_one_stream_ordered_rgb_alpha_both_loop_scope_and_memory(self):
        original=Image.Image.save
        def memory_only(image,target,*args,**kwargs):
            self.assertTrue(hasattr(target,'write'))
            return original(image,target,*args,**kwargs)
        with patch.object(Image.Image,'save',memory_only): result=self.run_node()
        self.assertEqual(len(Socket.instances),1)
        connection=Socket.instances[0]
        self.assertEqual(len(connection.frames),3)
        self.assertEqual(connection.setup['parameters']['nr_passes'],2)
        self.assertEqual(connection.setup['parameters']['shimmer_suppression'],.6)
        self.assertNotIn('iterations',connection.setup['parameters'])
        np.testing.assert_allclose(result.numpy(),self.images.mul(255).round().numpy()/255,atol=1e-7)
        self.assertTrue(connection.closed)
    def test_gpu_stabilization_request_and_late_fallback(self):
        self.run_node()
        self.assertNotIn('gpu_stabilization', Socket.instances[-1].setup)
        Socket.ready_fields={'stabilization_backend': 'native_gpu_residual'}
        Socket.result_fields={'stabilization_backend': 'host_final_composed_residual',
                              'stabilization_fallback_reason': 'GPU unavailable'}
        with self.assertLogs(module.LOG, level='INFO') as logs:
            self.run_node(gpu_stabilization=True, enable_frame_interpolation=True)
        setup=Socket.instances[-1].setup
        self.assertIs(setup['gpu_stabilization'], True)
        self.assertTrue(setup['enable_frame_interpolation'])
        self.assertTrue(any('native_gpu_residual' in line for line in logs.output))
        self.assertTrue(any('host_final_composed_residual' in line and 'GPU unavailable' in line for line in logs.output))

    def test_interpolation_motion_opt_in_and_fallback(self):
        self.run_node(enable_frame_interpolation=True)
        self.assertNotIn('gpu_interpolation_motion', Socket.instances[-1].setup)
        Socket.ready_fields = {'interpolation_motion_backend': 'opencv_opencl'}
        Socket.result_fields = {'interpolation_motion_backend': 'opencv_cpu',
                                'interpolation_motion_fallback_reason': 'OpenCL unavailable'}
        with self.assertLogs(module.LOG, level='INFO') as logs:
            self.run_node(enable_frame_interpolation=True, gpu_interpolation_motion=True)
        self.assertIs(Socket.instances[-1].setup['gpu_interpolation_motion'], True)
        self.assertTrue(any('opencv_opencl' in line and 'fall back internally' in line for line in logs.output))
        self.assertTrue(any('opencv_cpu' in line and 'OpenCL unavailable' in line for line in logs.output))
        self.run_node(gpu_interpolation_motion=True)
        self.assertNotIn('gpu_interpolation_motion', Socket.instances[-1].setup)
        self.images = self.images[:1]
        self.run_node(enable_frame_interpolation=True, gpu_interpolation_motion=True)
        self.assertNotIn('gpu_interpolation_motion', Socket.instances[-1].setup)

    def test_gpu_stabilization_does_not_change_non_neural_requests(self):
        self.run_node(gpu_stabilization=True, enable_neural_rendering=False, enable_frame_interpolation=True)
        self.assertNotIn('gpu_stabilization', Socket.instances[-1].setup)

    def test_mixed_resize_and_reversed_limits(self):
        result=self.run_node(enable_scaling=True,scale_type='large',smallMaxSize=192,largeMaxSize=64)
        self.assertEqual(tuple(result.shape),(3,64,192,4))
        self.assertEqual(Socket.instances[0].frames[0].size,(128,64))
    def test_center_crop_before_upload(self):
        self.run_node(enable_scaling=True,smallMaxSize=192,largeMaxSize=192,crop='center',scale_type='large')
        self.assertEqual(Socket.instances[0].frames[0].size,(96,96))
    def test_local_downscale_and_bypass_are_offline(self):
        with patch.object(module,'connect',side_effect=AssertionError('network')):
            self.assertIs(self.run_node(enable_neural_rendering=False),self.images)
            result=self.run_node(enable_neural_rendering=False,enable_scaling=True,sizing_mode='Multiplier',upscaling_factor=.5)
        self.assertEqual(tuple(result.shape),(3,48,64,4))
    def test_scaling_only_does_not_send_neural_controls(self):
        self.run_node(enable_scaling=True,enable_neural_rendering=False,sizing_mode='Multiplier',upscaling_factor=2,nr_passes=0)
        self.assertEqual(Socket.instances[0].setup['parameters'],{})
        self.assertFalse(Socket.instances[0].setup['enable_neural_rendering'])
    def test_diskimage_input_and_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            disk=self.run_node(return_type='DiskImage',output_dir=directory)
            self.assertEqual(len(list(Path(disk.output_dir).glob('*.png'))),3)
            self.assertEqual(tuple(disk[0].shape),(96,128,4))
            result=self.node.enhance(disk,enable_scaling=False,return_type='Tensor')[0]
            self.assertEqual(tuple(result.shape),(3,96,128,4))
            same_type=self.node.enhance(disk,enable_scaling=False,output_dir=directory)[0]
            self.assertIsInstance(same_type,module.DiskImage)
    def test_bad_output_order_and_failure_remove_partial_disk_output(self):
        for bad in (False,True):
            Socket.bad_index=bad; Socket.error_after=None if bad else 1
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises((RuntimeError,ValueError)):
                    self.run_node(return_type='DiskImage',output_dir=directory)
                self.assertFalse(list(Path(directory).iterdir()))
    def test_combined_interpolation_uploads_each_source_once_and_counts_outputs(self):
        for multiplier in (2,3,4,8):
            result=self.run_node(enable_frame_interpolation=True,interpolation_multiplier=multiplier)
            self.assertEqual(tuple(result.shape),(2*multiplier+1,96,128,4))
            connection=Socket.instances[-1]
            self.assertEqual(len(connection.frames),3)
            self.assertEqual(connection.setup['version'],2)
            self.assertEqual(connection.setup['interpolation_multiplier'],multiplier)

    def test_interpolation_only_and_downscale_still_contact_server(self):
        result=self.run_node(enable_frame_interpolation=True,enable_neural_rendering=False,
            enable_scaling=True,sizing_mode='Multiplier',upscaling_factor=.5)
        self.assertEqual(tuple(result.shape),(5,48,64,4))
        self.assertEqual(Socket.instances[-1].setup['parameters'],{})
        self.assertEqual(Socket.instances[-1].frames[0].size,(64,48))

    def test_single_frame_skips_interpolation_and_disabled_options_are_ignored(self):
        self.images=self.images[:1]
        self.assertIs(self.run_node(enable_frame_interpolation=True,enable_neural_rendering=False),self.images)
        self.assertFalse(Socket.instances)
        self.run_node(interpolation_multiplier=99)
        self.assertEqual(Socket.instances[-1].setup['version'],1)

    def test_combined_recovery_keeps_only_complete_lossless_webp_output(self):
        Socket.recovery_failures=1
        with tempfile.TemporaryDirectory() as directory:
            result=self.run_node(enable_frame_interpolation=True,interpolation_multiplier=4,
                return_type='DiskImage',output_dir=directory,format='webp',prefix='enhanced',start_sequence=100)
            self.assertEqual(len(Socket.instances),2)
            self.assertEqual(len(result),9)
            self.assertEqual(len(list(Path(directory).iterdir())),1)
            self.assertTrue((Path(result.output_dir)/'enhanced_000100.webp').is_file())
            self.assertEqual(len(list(Path(result.output_dir).glob('*.webp'))),9)
            np.testing.assert_allclose(result[0].numpy(), self.images[0].mul(255).round().numpy()/255,atol=1e-7)

    def test_output_names_and_formats_cannot_escape_output_folder(self):
        for options in (dict(prefix='../escape'),dict(prefix='a/b'),dict(prefix='a\\b'),dict(format='../png')):
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    self.run_node(return_type='DiskImage',output_dir=directory,**options)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_jpeg_disk_output_quality_rgb_metadata_and_png_transport(self):
        self.images=torch.zeros(3,96,128,4)
        self.images[...,0]=1  # Transparent red should become white in JPEG.
        original=Image.Image.save
        qualities=[]
        def observe(image,target,*args,**kwargs):
            if isinstance(target,Path) and target.suffix=='.jpg':
                qualities.append(kwargs.get('quality'))
            else:
                self.assertEqual(kwargs.get('format'),'PNG')
            return original(image,target,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory,patch.object(Image.Image,'save',observe):
            result=self.run_node(enable_frame_interpolation=True,return_type='DiskImage',
                output_dir=directory,format='jpg',quality=87)
            self.assertEqual(result.shape,(5,96,128,3))
            self.assertEqual(tuple(result[0].shape),(96,128,3))
            self.assertTrue(torch.all(result[0]>.99))
            self.assertEqual(qualities,[87]*5)
            for path in Path(result.output_dir).glob('*.jpg'):
                with Image.open(path) as image:
                    self.assertEqual((image.format,image.mode),('JPEG','RGB'))
            self.assertEqual(Socket.instances[-1].frames[0].mode,'RGBA')
            self.assertNotIn('quality',Socket.instances[-1].setup)

    def test_jpeg_format_converts_disk_input_even_without_rendering(self):
        with tempfile.TemporaryDirectory() as directory:
            source=self.run_node(return_type='DiskImage',output_dir=directory)
            with patch.object(module,'connect',side_effect=AssertionError('network')):
                result=self.node.enhance(source,enable_scaling=False,enable_neural_rendering=False,
                    return_type='DiskImage',output_dir=directory,format='jpg')[0]
            self.assertIsNot(result,source)
            self.assertEqual(result.format,'jpg')
            self.assertEqual(result.shape[-1],3)
            self.assertEqual(len(list(Path(result.output_dir).glob('*.jpg'))),3)

    def test_disk_codecs_numbering_and_lossless_transport(self):
        for fmt,quality,workers in [('jpg',70,0),('jpg',101,2),('png',95,2),('webp',80,1),('webp',101,2)]:
            with self.subTest(format=fmt,quality=quality), tempfile.TemporaryDirectory() as directory:
                disk=self.run_node(return_type='DiskImage',output_dir=directory,format=fmt,
                    quality=quality,num_workers=workers,compression_level=9,prefix='enhanced',start_sequence=42,
                    webp_lossless=not (fmt=='webp' and quality<101))
                self.assertEqual(disk.format,fmt)
                self.assertEqual(disk.start_sequence,42)
                self.assertEqual(sorted(p.name for p in Path(disk.output_dir).iterdir()),
                    [f'enhanced_{i:06d}.{fmt}' for i in range(42,45)])
                self.assertEqual(tuple(disk[0].shape),(96,128,3 if fmt=='jpg' else 4))
                for i,frame in enumerate(Socket.instances[-1].frames):
                    np.testing.assert_array_equal(np.array(frame),self.images[i].mul(255).round().byte().numpy())
                if fmt=='png' or (fmt=='webp' and quality==101):
                    np.testing.assert_array_equal(disk[0].mul(255).round().byte().numpy(),
                        self.images[0].mul(255).round().byte().numpy())
    def test_explicit_disk_output_converts_existing_disk_even_when_bypassed(self):
        with tempfile.TemporaryDirectory() as directory:
            disk=self.run_node(return_type='DiskImage',output_dir=directory)
            with patch.object(module,'connect',side_effect=AssertionError('network')):
                converted=self.node.enhance(disk,enable_scaling=False,enable_neural_rendering=False,
                    return_type='DiskImage',output_dir=directory,format='jpg')[0]
            self.assertEqual(converted.format,'jpg')
            self.assertNotEqual(converted.output_dir,disk.output_dir)
            self.assertTrue(list(Path(disk.output_dir).glob('*.png')))
    def test_invalid_disk_settings_fail_before_connect(self):
        for settings in [dict(format='bmp'),dict(prefix='../escape'),dict(prefix='a/b'),
                         dict(quality=0),dict(num_workers=17),dict(start_sequence=-1)]:
            with self.subTest(settings=settings), patch.object(module,'connect',side_effect=AssertionError('network')):
                with self.assertRaises(ValueError): self.run_node(return_type='DiskImage',**settings)
    def test_disk_write_failure_cleans_only_own_run(self):
        original=Image.Image.save
        def fail_disk(image,target,*args,**kwargs):
            if isinstance(target,Path): raise OSError('disk full test')
            return original(image,target,*args,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            keep=Path(directory)/'keep.txt'; keep.write_text('preserve')
            with patch.object(Image.Image,'save',fail_disk), self.assertRaises(OSError):
                self.run_node(return_type='DiskImage',output_dir=directory,num_workers=2)
            self.assertEqual(list(Path(directory).iterdir()),[keep])
    def test_input_controls_have_tooltips_without_outer_iterations_or_hdr(self):
        schema=self.node.INPUT_TYPES(); fields=schema['required']|schema['optional']
        self.assertNotIn('iterations',fields)
        self.assertNotIn('hdr_mode',fields)
        self.assertIn('shimmer_suppression',fields)
        for name,value in fields.items(): self.assertTrue(value[1].get('tooltip'),name)




class DirectSocket(Socket):
    mismatch = False
    wrong_order = False
    missing_output = False
    instances = []

    def send(self, data):
        if isinstance(data, str):
            value = json.loads(data)
            if value.get('version') == 3:
                self.setup = value
                self.direct = value['direct_output']
                self.multiplier = value['interpolation_multiplier'] if value['enable_frame_interpolation'] else 1
                self.output_count = (value['frame_count'] - 1) * self.multiplier + 1
                self.sent = 0
                Path(self.direct['directory'], '.vts-reply').write_text('wrong' if self.mismatch else self.direct['probe'], encoding='ascii')
                self.messages.put(json.dumps(dict(type='direct_ready', version=3)))
                return
            if value.get('type') == 'direct_confirm':
                self.messages.put(json.dumps(dict(type='ready', version=3, chunk_bytes=module.CHUNK_BYTES,
                    output_count=self.output_count, width=self.setup['target_width'], height=self.setup['target_height'],
                    channels=self.setup['channels'], direct_output=True, frame_limit=self.setup['frame_limit'])))
                return
            if value.get('type') == 'end' and hasattr(self, 'direct'):
                if self.missing_output:
                    Path(self.direct['directory'], f"{self.direct['prefix']}_{self.direct['start_sequence']:06d}.{self.direct['format']}").unlink()
                self.messages.put(json.dumps(dict(type='done', stats=dict(frames=len(self.frames), output_frames=self.sent),
                    direct_output=dict(count=self.sent, width=self.setup['target_width'], height=self.setup['target_height'],
                                       channels=3 if self.direct['format'] == 'jpg' else self.setup['channels']))))
                return
            return super().send(data)
        if not hasattr(self, 'direct'):
            return super().send(data)
        self.data.extend(data)
        if len(self.data) == self.header['bytes']:
            source = (Image.frombytes('RGBA' if self.setup['channels'] == 4 else 'RGB',
                        (self.setup['width'], self.setup['height']), bytes(self.data))
                      if self.setup.get('input_format') == 'raw' else Image.open(io.BytesIO(self.data)))
            with source as image:
                self.frames.append(image.copy())
                for _ in range(1 if self.header['index'] == 0 else self.multiplier):
                    ordinal = self.sent
                    path = Path(self.direct['directory'], f"{self.direct['prefix']}_{self.direct['start_sequence'] + ordinal:06d}.{self.direct['format']}")
                    if ordinal in self.direct['tail_indices']:
                        image.save(Path(self.direct['directory'], f'.vts-context-{ordinal:06d}.png'))
                    if self.direct['format'] == 'jpg':
                        image.convert('RGB').save(path)
                    else:
                        image.save(path)
                    self.sent += 1
            self.messages.put(json.dumps(dict(type='frame_done', index=99 if self.wrong_order else self.header['index'], written=self.sent, **self.result_fields)))


class DirectOutputTests(unittest.TestCase):
    def setUp(self):
        DirectSocket.instances = []
        DirectSocket.result_fields = {}
        DirectSocket.mismatch = DirectSocket.wrong_order = DirectSocket.missing_output = False
        self.images = torch.rand(2, 64, 64, 3)
        self.node = module.VTSMerserkTemporalEnhance()

    def run_direct(self, directory, **kw):
        return self.node.enhance(self.images, enable_scaling=False, return_type='DiskImage',
                                 output_dir=directory, _enhanced_output=True, **kw)[0]

    def test_direct_upload_chunk_acknowledgement(self):
        class ChunkDirectSocket(DirectSocket):
            ack = 1049
            instances = []
            def send(self, data):
                if isinstance(data, str) and json.loads(data).get('type') == 'direct_confirm':
                    self.messages.put(json.dumps(dict(type='ready', version=3, chunk_bytes=module.CHUNK_BYTES,
                        output_count=self.output_count, width=self.setup['target_width'], height=self.setup['target_height'],
                        channels=self.setup['channels'], direct_output=True, frame_limit=self.setup['frame_limit'],
                        upload_chunk_bytes=self.ack)))
                    return
                return super().send(data)
        for ack in (1049, None, 1048):
            ChunkDirectSocket.instances = []
            ChunkDirectSocket.ack = ack
            with self.subTest(ack=ack), tempfile.TemporaryDirectory() as directory, \
                 patch.object(module, 'connect', ChunkDirectSocket), patch.object(module, '_windows_path', str):
                if ack == 1049:
                    self.run_direct(directory, _direct_disk_write=True, _upload_chunk_mib=0.001)
                    self.assertEqual(ChunkDirectSocket.instances[-1].setup['upload_chunk_bytes'], 1049)
                else:
                    with self.assertRaisesRegex(ValueError, 'did not confirm.*upload chunk size'):
                        self.run_direct(directory, _direct_disk_write=True, _upload_chunk_mib=0.001)
                    self.assertEqual(len(ChunkDirectSocket.instances), 1)
                    self.assertEqual(ChunkDirectSocket.instances[0].frames, [])

    def test_upload_summary_direct_counts_bytes_and_credits(self):
        class MeasuringDirectSocket(DirectSocket):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.upload_bytes = 0
            def send(self, data):
                if isinstance(data, str):
                    value = json.loads(data)
                    if value.get('type') == 'frame':
                        self.upload_bytes += value['bytes']
                return super().send(data)
        for limit in (0, 1):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as directory, \
                 patch.object(module, 'connect', MeasuringDirectSocket), patch.object(module, '_windows_path', str), \
                 patch.object(module.LOG, 'info') as info:
                self.run_direct(directory, _direct_disk_write=True, frame_limit=limit)
                summaries = [call.args for call in info.call_args_list if call.args[0].startswith('Merserk upload complete:')]
                self.assertEqual(len(summaries), 1)
                line = summaries[0][0] % summaries[0][1:]
                self.assertIn(f'mode=direct frame_limit={limit} frames=2 bytes={MeasuringDirectSocket.instances[-1].upload_bytes}', line)
                self.assertIn(f'credit_count={0 if limit == 0 else 2}', line)

    def test_disabled_bypasses_translation_and_uses_legacy(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(module, 'connect', Socket), \
             patch.object(module, '_windows_path', side_effect=AssertionError('must not translate')):
            self.run_direct(directory)
            self.assertEqual(Socket.instances[-1].setup['version'], 1)

    def test_formats_names_settings_and_lossless_selected_context(self):
        DirectSocket.result_fields = {'stabilization_backend': 'host_final_composed_residual',
                                      'stabilization_fallback_reason': 'GPU unavailable'}
        for fmt, quality in [('jpg', 87), ('png', 95), ('webp', 101)]:
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as directory, \
                 patch.object(module, 'connect', DirectSocket), patch.object(module, '_windows_path', str):
                observed = []
                result = self.run_direct(directory, _direct_disk_write=True, format=fmt, quality=quality,
                    prefix='mapped', start_sequence=12, compression_level=3, enable_frame_interpolation=True,
                    interpolation_multiplier=2, gpu_stabilization=True, _direct_tail_indices=[0, 2],
                    _frame_observer=lambda index, image: observed.append((index, np.array(image))))
                self.assertIs(DirectSocket.instances[-1].setup['gpu_stabilization'], True)
                setup = DirectSocket.instances[-1].setup['direct_output']
                self.assertEqual((setup['format'], setup['quality'], setup['compression_level']), (fmt, quality, 3))
                self.assertEqual([x[0] for x in observed], [0, 2])
                np.testing.assert_array_equal(observed[0][1], (self.images[0].numpy() * 255).round().astype(np.uint8))
                self.assertEqual(sorted(p.name for p in Path(result.output_dir).iterdir()),
                                 [f'mapped_{i:06d}.{fmt}' for i in range(12, 15)])

    def test_probe_mismatch_uses_fresh_legacy_before_upload(self):
        DirectSocket.mismatch = True
        with tempfile.TemporaryDirectory() as directory, patch.object(module, 'connect', DirectSocket), \
             patch.object(module, '_windows_path', str):
            result = self.run_direct(directory, _direct_disk_write=True)
            self.assertEqual(len(DirectSocket.instances), 2)
            self.assertEqual(DirectSocket.instances[0].frames, [])
            self.assertEqual(DirectSocket.instances[1].setup['version'], 1)
            self.assertEqual(len(result), 2)

    def test_wrong_frame_order_cleans_staging_without_legacy_retry(self):
        DirectSocket.wrong_order = True
        with tempfile.TemporaryDirectory() as directory, patch.object(module, 'connect', DirectSocket), \
             patch.object(module, '_windows_path', str):
            with self.assertRaises(ValueError):
                self.run_direct(directory, _direct_disk_write=True)
            self.assertEqual(len(DirectSocket.instances), 1)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_missing_file_is_rejected_and_cleaned(self):
        DirectSocket.missing_output = True
        with tempfile.TemporaryDirectory() as directory, patch.object(module, 'connect', DirectSocket), \
             patch.object(module, '_windows_path', str):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                self.run_direct(directory, _direct_disk_write=True)
            self.assertEqual(len(DirectSocket.instances), 1)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()


class ParallelUploadTests(unittest.TestCase):
    def setUp(self):
        self.node = module.VTSMerserkTemporalEnhance()
        # Each frame has a distinct, exactly representable byte value.
        self.images = torch.stack([torch.full((64, 64, 3), i / 255) for i in range(7)])
        Socket.instances = []
        DirectSocket.instances = []
        DirectSocket.mismatch = DirectSocket.wrong_order = DirectSocket.missing_output = False
        Socket.result_fields = DirectSocket.result_fields = {}

    def test_out_of_order_encoding_preserves_png_bytes_and_order(self):
        original_save = Image.Image.save
        for direct in (False, True):
            for limit in (0, 1):
                for interpolate in (False, True):
                    with self.subTest(direct=direct, limit=limit, interpolate=interpolate), tempfile.TemporaryDirectory() as directory:
                        later_done = module.threading.Event()
                        first_three_started = module.threading.Barrier(3, timeout=5)
                        completion = []
                        def save(image, fp, *args, **kwargs):
                            if module.threading.current_thread().name.startswith('vts-temporal-png'):
                                ordinal = image.getpixel((0, 0))[0]
                                # All three initial reservations must encode at once.
                                if ordinal < 3:
                                    first_three_started.wait()
                                if ordinal == 0 and not later_done.wait(5):
                                    raise AssertionError('later PNG did not finish')
                                result = original_save(image, fp, *args, **kwargs)
                                completion.append(ordinal)
                                if ordinal == 1: later_done.set()
                                return result
                            return original_save(image, fp, *args, **kwargs)
                        base = DirectSocket if direct else Socket
                        class CaptureSocket(base):
                            def __init__(self, *args, **kwargs):
                                super().__init__(*args, **kwargs)
                                self.payloads = []
                                self.indices = []
                            def send(self, data):
                                if isinstance(data, str) and json.loads(data).get('type') == 'frame':
                                    self.indices.append(json.loads(data)['index'])
                                result = super().send(data)
                                if isinstance(data, bytes) and len(self.data) == self.header['bytes']:
                                    self.payloads.append(bytes(self.data))
                                return result
                        options = dict(enable_scaling=False, frame_limit=limit,
                                       enable_frame_interpolation=interpolate)
                        if direct:
                            options.update(return_type='DiskImage', output_dir=directory,
                                           _enhanced_output=True, _direct_disk_write=True)
                        with patch.object(Image.Image, 'save', save), patch.object(module, 'connect', CaptureSocket),                              patch.object(module, '_windows_path', str), patch.object(module.LOG, 'info') as info:
                            self.node.enhance(self.images, **options)
                        connection = CaptureSocket.instances[-1]
                        self.assertLess(completion.index(1), completion.index(0))
                        self.assertEqual(connection.indices, list(range(len(self.images))))
                        expected = []
                        for frame in self.images:
                            with Image.fromarray((frame * 255).round().byte().numpy()) as image, io.BytesIO() as buffer:
                                original_save(image, buffer, format='PNG', compress_level=1)
                                expected.append(buffer.getvalue())
                        self.assertEqual(connection.payloads, expected)
                        summaries = [c.args for c in info.call_args_list if c.args[0].startswith('Merserk upload complete:')]
                        self.assertEqual(len(summaries), 1)
                        line = summaries[0][0] % summaries[0][1:]
                        self.assertIn('next_png_wait_total_s=', line)
                        self.assertIn('prepare/png totals are worker-seconds', line)
                        self.assertIn('peak_ready_frames=', line)

    def test_credit_wait_reserves_configured_lookahead_frames(self):
        original_save = Image.Image.save
        completed = []
        full = module.threading.Event()
        lock = module.threading.Lock()
        def save(image, fp, *args, **kwargs):
            result = original_save(image, fp, *args, **kwargs)
            if module.threading.current_thread().name.startswith('vts-temporal-png'):
                with lock:
                    completed.append(image.getpixel((0, 0))[0])
            return result
        finished_count = [0]
        encoder_workers = []
        class ObservedExecutor(module.ThreadPoolExecutor):
            def submit(self, fn, *args, **kwargs):
                future = super().submit(fn, *args, **kwargs)
                if self._thread_name_prefix == 'vts-temporal-png':
                    encoder_workers.append(self._max_workers)
                    def finished(_):
                        with lock:
                            finished_count[0] += 1
                            if finished_count[0] == 3: full.set()
                    future.add_done_callback(finished)
                return future
        class GatedSocket(Socket):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.ready_read = False
                self.observed = None
            def recv(self, timeout=None):
                if self.ready_read and self.observed is None:
                    if not full.wait(5): raise AssertionError('lookahead did not fill')
                    with lock: self.observed = list(completed)
                self.ready_read = True
                return super().recv(timeout)
        with patch.object(Image.Image, 'save', save), patch.object(module, 'connect', GatedSocket),              patch.object(module, 'ThreadPoolExecutor', ObservedExecutor), patch.object(module.LOG, 'info') as info:
            self.node.enhance(self.images, enable_scaling=False, frame_limit=1, _png_encode_workers=2)
        # Frame 0 was sent; frames 1-2 occupy the lookahead slots,
        # including the next frame while it waits for credit.
        self.assertEqual(set(encoder_workers), {2})
        self.assertEqual(sorted(GatedSocket.instances[-1].observed), [0, 1, 2])
        summary = next(c.args for c in info.call_args_list if c.args[0].startswith('Merserk upload complete:'))
        line = summary[0] % summary[1:]
        self.assertIn('peak_ready_frames=2', line)
        self.assertNotIn('peak_ready_bytes=0', line)

    def test_later_worker_failure_drains_and_never_completes(self):
        original_save = Image.Image.save
        active = set()
        lock = module.threading.Lock()
        later = module.threading.Event()
        def save(image, fp, *args, **kwargs):
            if not module.threading.current_thread().name.startswith('vts-temporal-png'):
                return original_save(image, fp, *args, **kwargs)
            ordinal = image.getpixel((0, 0))[0]
            with lock: active.add(ordinal)
            try:
                if ordinal == 0 and not later.wait(5): raise AssertionError('later worker did not run')
                if ordinal == 1:
                    later.set()
                    raise ValueError('PNG worker failed')
                return original_save(image, fp, *args, **kwargs)
            finally:
                with lock: active.remove(ordinal)
        with patch.object(Image.Image, 'save', save), patch.object(module, 'connect', Socket),              patch.object(module.LOG, 'info') as info:
            with self.assertRaisesRegex(ValueError, 'PNG worker failed'):
                self.node.enhance(self.images, enable_scaling=False, frame_limit=1)
        self.assertFalse(active)
        self.assertTrue(Socket.instances[-1].closed)
        self.assertFalse(any(c.args[0].startswith('Merserk upload complete:') for c in info.call_args_list))

    def test_receiver_cancellation_drains_running_encoders(self):
        original_save = Image.Image.save
        lock = module.threading.Lock()
        both_started = module.threading.Event()
        release = module.threading.Event()
        active = set()
        def save(image, fp, *args, **kwargs):
            if not module.threading.current_thread().name.startswith('vts-temporal-png'):
                return original_save(image, fp, *args, **kwargs)
            ordinal = image.getpixel((0, 0))[0]
            if ordinal not in (1, 2):
                return original_save(image, fp, *args, **kwargs)
            with lock:
                active.add(ordinal)
                if len(active) == 2: both_started.set()
            try:
                if not release.wait(5): raise AssertionError('receiver did not cancel')
                return original_save(image, fp, *args, **kwargs)
            finally:
                with lock: active.remove(ordinal)
        class CancelSocket(Socket):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.ready_read = False
            def recv(self, timeout=None):
                if self.ready_read:
                    try:
                        if not both_started.wait(5): raise AssertionError('workers did not start')
                        raise ValueError('receiver cancelled')
                    finally:
                        release.set()
                self.ready_read = True
                return super().recv(timeout)
        with patch.object(Image.Image, 'save', save), patch.object(module, 'connect', CancelSocket),              patch.object(module.LOG, 'info') as info:
            with self.assertRaisesRegex(ValueError, 'receiver cancelled'):
                self.node.enhance(self.images, enable_scaling=False, frame_limit=1)
        self.assertFalse(active)
        self.assertTrue(CancelSocket.instances[-1].closed)
        self.assertFalse(any(c.args[0].startswith('Merserk upload complete:') for c in info.call_args_list))
