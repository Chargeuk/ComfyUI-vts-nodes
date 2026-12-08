"""Independent spatial/temporal VAE tiling and optional video postprocessing."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import shutil
import sys
import tempfile
import threading
import weakref

import folder_paths
import numpy as np
import torch
from comfy import model_management

_node_dir = os.path.dirname(__file__)
if _node_dir not in sys.path:
    sys.path.append(_node_dir)

from VTS_VAEDecodeTiled import VTS_VAEDecodeTiled
from VTS_VAEDecodeTiledColourMatch import _context_video, _fast_decoder_class, _merserk_inputs, _offload_fast_model
from VTS_MiniMaxH3MotionContext import FRAME_PER_TOKEN, _context_length, _pixel_frames, _resize, _steps_for_frames
from VTS_MerserkTemporalEnhance import (VTSMerserkTemporalEnhance, MerserkStartupError,
                                         MerserkInterpolationUnavailable)
from vtsUtils import DiskImage, ensure_image_output_defaults, get_default_image_output_types, resolve_list_mapped_output_identity, save_images
from vts_latent_nodes import disk_latent_node
from vts_h3_context import context_controls, store_context
from vts_merserk_settings import merserk_input_types, merserk_settings, temporal_options

LOG = logging.getLogger(__name__)
CONTEXT_SOURCES = ["None", "Provided context samples", "Decoded frames (before RelayVSR)",
                   "Processed frames (before Merserk)", "Merserk — original frames",
                   "Merserk — interpolated frames"]


def _positions(length, size, overlap):
    size = max(1, min(length, size))
    overlap = min(max(0, overlap), size - 1)
    positions = [0]
    while positions[-1] + size < length:
        positions.append(min(positions[-1] + size - overlap, length - size))
    return [(p, min(p + size, length)) for p in positions]


def _ramp(length, start, end, total, overlap, device):
    weight = torch.ones(length, device=device, dtype=torch.float32)
    n = min(overlap, length)
    if n and start:
        weight[:n] = torch.arange(1, n + 1, device=device) / (n + 1)
    if n and end < total:
        weight[-n:] = torch.minimum(weight[-n:], torch.arange(n, 0, -1, device=device) / (n + 1))
    return weight


def _forecast(vae, latent, fast):
    """Return exact decoded dimensions and the frame count for a latent prefix."""
    spatial = 16 if fast else int(vae.spacial_compression_decode())
    if latent.ndim == 4:
        return latent.shape[-2] * spatial, latent.shape[-1] * spatial, 1, lambda n: n
    stage = getattr(vae, "first_stage_model", None)
    if fast:
        frames = lambda n: _pixel_frames(n) if n else 0
    elif callable(getattr(stage, "decode_output_shape", None)):
        def frames(n):
            if not n:
                return 0
            shape = list(latent.shape)
            shape[2] = n
            return int(stage.decode_output_shape(shape)[2])
    else:
        ratio = getattr(vae, "upscale_ratio", None)
        temporal = ratio[0] if isinstance(ratio, (tuple, list)) else vae.temporal_compression_decode()
        frames = lambda n: (int(temporal(n)) if callable(temporal) else int(n * (temporal or 1))) if n else 0
    return latent.shape[-2] * spatial, latent.shape[-1] * spatial, frames(latent.shape[2]), frames


def _decode_tiles(vae, latent, decode_piece, tile_x, tile_y, overlap, tile_t, overlap_t, fast=False):
    height, width, count, frame_at = _forecast(vae, latent, fast)
    spatial = 16 if fast else int(vae.spacial_compression_decode())
    spatial_tiled = tile_x > 0 and tile_y > 0 and (tile_x < width or tile_y < height)
    video = latent.ndim == 5
    temporal_tiled = video and count > 1 and tile_t > 0 and tile_t < count
    if not spatial_tiled and not temporal_tiled:
        images = decode_piece(latent)
        return images.reshape(-1, *images.shape[-3:]) if images.ndim == 5 else images
    xsize = max(1, tile_x // spatial) if spatial_tiled else latent.shape[-1]
    ysize = max(1, tile_y // spatial) if spatial_tiled else latent.shape[-2]
    ov = max(0, overlap // spatial) if spatial_tiled else 0
    xs = _positions(latent.shape[-1], xsize, ov)
    ys = _positions(latent.shape[-2], ysize, ov)
    h3 = video and latent.shape[1] == 24 and (fast or callable(getattr(getattr(vae, "first_stage_model", None), "decode_output_shape", None)))
    if temporal_tiled:
        steps = int(latent.shape[2])
        # H3 windows must start at a five-token cycle, including their context.
        if h3:
            core = max(5, (tile_t // 17) * 5)
            # The causal H3 decoder needs neighboring tokens at boundaries.
            # Fast H3 can honor zero overlap directly.
            context = ((max(0, overlap_t) + 16) // 17) * 5
            if not fast:
                context = max(5, context)
        else:
            ratio = max(1, count / steps)
            core = max(1, int(tile_t / ratio))
            context = int((max(0, overlap_t) + ratio - 1) / ratio)
        intervals = [(s, min(s + core, steps)) for s in range(0, steps, core)]
    else:
        context = 0
        intervals = [(0, int(latent.shape[2]) if video else 1)]
    output = None
    for start, end in intervals:
        model_management.throw_exception_if_processing_interrupted()
        a, b = max(0, start - context), min(latent.shape[2], end + context) if video else 1
        # Overlap must not turn each requested short-clip tile into a full decode.
        # Keep the H3 start phase aligned and retain whichever context fits.
        if temporal_tiled and len(intervals) > 1 and a == 0 and b == latent.shape[2]:
            if start > 0:
                a = start
            else:
                b = max(end, b - 1)
        dest0, dest1 = (frame_at(start), frame_at(end)) if video else (0, 1)
        local0 = frame_at(start - a)
        wanted = dest1 - dest0
        # Causal VAEs often emit only one frame for a fresh first token. Add
        # the minimum preceding context when a split would otherwise lose frames.
        while video and a > 0 and frame_at(b - a) < local0 + wanted:
            a = max(0, a - (5 if h3 else 1))
            local0 = frame_at(start - a)
        canvas = weights = None
        for y0, y1 in ys:
            for x0, x1 in xs:
                piece = latent[:, :, a:b, y0:y1, x0:x1] if video else latent[:, :, y0:y1, x0:x1]
                try:
                    decoded = decode_piece(piece)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower() or "out of vram" in str(exc).lower():
                        raise RuntimeError("VAE tile decode ran out of memory: latent shape %s, tile x=%d:%d y=%d:%d t=%d:%d; reduce tile sizes." % (tuple(latent.shape), x0, x1, y0, y1, a, b)) from exc
                    raise
                if video:
                    if decoded.ndim == 4:
                        decoded = decoded.reshape(latent.shape[0], -1, *decoded.shape[-3:])
                    if decoded.ndim != 5 or decoded.shape[1] < local0 + wanted:
                        raise ValueError("VAE temporal tile produced an incompatible frame count.")
                    decoded = decoded[:, local0:local0 + wanted]
                else:
                    decoded = decoded.unsqueeze(1)
                py0, py1, px0, px1 = y0 * spatial, y1 * spatial, x0 * spatial, x1 * spatial
                if tuple(decoded.shape[2:4]) != (py1 - py0, px1 - px0):
                    raise ValueError("VAE tile output has unexpected spatial dimensions: %s." % (tuple(decoded.shape),))
                if canvas is None:
                    canvas = torch.zeros((latent.shape[0], wanted, height, width, decoded.shape[-1]), device=decoded.device, dtype=decoded.dtype)
                    weights = torch.zeros((height, width), device=decoded.device, dtype=torch.float32)
                wy = _ramp(py1 - py0, py0, py1, height, ov * spatial, decoded.device)
                wx = _ramp(px1 - px0, px0, px1, width, ov * spatial, decoded.device)
                weight = wy[:, None] * wx[None, :]
                canvas[:, :, py0:py1, px0:px1] += decoded * weight[None, None, :, :, None]
                weights[py0:py1, px0:px1] += weight
        canvas /= weights.clamp_min(1e-8)[None, None, :, :, None]
        if output is None:
            output = torch.empty((latent.shape[0], count, height, width, canvas.shape[-1]), device=canvas.device, dtype=canvas.dtype)
        output[:, dest0:dest1] = canvas
    return output.reshape(-1, height, width, output.shape[-1])


class _PreparedCapture:
    """Collect selected prepared frames, staging disk files without retaining a batch."""
    def __init__(self, count, start, end, controls):
        if type(start) is not int or type(end) is not int or count <= 0:
            raise ValueError('Pre-Merserk frame range needs integer indices and a nonempty source.')
        if start < 0:
            start += count
        if end < 0:
            end += count
        if not 0 <= start < count or end < 0:
            raise ValueError('Pre-Merserk frame range index is outside the source frames.')
        self.source_count = count
        self.start, self.end = start, min(count - 1, end)
        self.count = (self.end - self.start) % count + 1
        self.controls = controls
        self.lock = threading.Lock()
        self.seen = set()
        self.tensor = None
        self.shape = None
        self.stage = None
        self.writer = None
        self.pending = deque()
        if controls['return_type'] not in ('Tensor', 'DiskImage'):
            raise ValueError('Pre-Merserk return type must be Tensor or DiskImage.')
        self.prefix, self.sequence = resolve_list_mapped_output_identity(controls['prefix'], controls['start_sequence'])
        if controls['return_type'] == 'DiskImage':
            if not self.prefix or self.prefix in ('.', '..') or any(c in self.prefix for c in '/\\:'):
                raise ValueError('Pre-Merserk prefix must be a filename, not a path.')
            os.makedirs(controls['output_dir'], exist_ok=True)
            workers = controls['num_workers']
            if type(workers) is not int or workers < 0:
                raise ValueError('Pre-Merserk image worker count must be a non-negative integer.')
            self.stage = tempfile.TemporaryDirectory(prefix='vts-pre-merserk-', dir=controls['output_dir'])
            if workers:
                self.writer = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='vts-pre-merserk')

    def _drain(self):
        while self.pending:
            self.pending.popleft().result()

    def reset(self):
        with self.lock:
            self._drain()
            self.seen.clear()
            self.tensor = None
            self.shape = None
            if self.stage:
                for name in os.listdir(self.stage.name):
                    os.unlink(os.path.join(self.stage.name, name))

    def observe(self, index, image):
        if not 0 <= index < self.source_count:
            return
        relative = (index - self.start) % self.source_count
        if relative >= self.count:
            return
        frame = (image.detach().cpu().float().clone() if isinstance(image, torch.Tensor)
                 else torch.from_numpy(np.array(image, dtype=np.float32) / 255))
        with self.lock:
            if relative in self.seen:
                return
            if self.shape is None:
                self.shape = tuple(frame.shape)
            elif self.shape != tuple(frame.shape):
                raise ValueError('Prepared frames have inconsistent dimensions.')
            if self.stage:
                # Preserve exact byte values when converting prepared PIL frames back to disk.
                if not isinstance(image, torch.Tensor):
                    frame = torch.nextafter(frame, torch.full_like(frame, float('inf')))
                def save():
                    save_images(image=frame.unsqueeze(0), prefix=self.prefix, start_sequence=self.sequence + relative,
                        output_dir=self.stage.name, format=self.controls['format'], num_workers=0,
                        compression_level=self.controls['compression_level'], quality=self.controls['quality'])
                if self.writer:
                    if len(self.pending) >= self.controls['num_workers']:
                        self.pending.popleft().result()
                    self.pending.append(self.writer.submit(save))
                else:
                    save()
            else:
                if self.tensor is None:
                    self.tensor = torch.empty((self.count, *self.shape), dtype=frame.dtype, device='cpu')
                self.tensor[relative].copy_(frame)
            self.seen.add(relative)

    def use_input(self, images):
        """Capture an unchanged decoded batch without copying an entire Tensor."""
        if self.stage:
            for relative in range(self.count):
                index = (self.start + relative) % self.source_count
                self.observe(index, images[index])
        else:
            if self.start == 0 and self.count == len(images):
                self.tensor = images
            elif self.start <= self.end:
                self.tensor = images[self.start:self.end + 1].clone()
            else:
                self.tensor = torch.cat((images[self.start:], images[:self.end + 1]), dim=0)
            self.shape = tuple(images.shape[1:])
            self.seen = set(range(self.count))

    def finish(self):
        with self.lock:
            self._drain()
        if len(self.seen) != self.count:
            raise ValueError('Pre-Merserk capture did not receive all selected frames.')
        if not self.stage:
            return self.tensor
        directory, fmt = self.controls['output_dir'], self.controls['format'].lower()
        fmt = 'jpg' if fmt == 'jpeg' else fmt
        for index in range(self.count):
            filename = f"{self.prefix}_{self.sequence + index:06d}.{fmt}"
            os.replace(os.path.join(self.stage.name, filename), os.path.join(directory, filename))
        result = DiskImage(prefix=self.prefix, start_sequence=self.sequence, number_of_images=self.count,
                           output_dir=directory, format=fmt, image=None,
                           compression_level=self.controls['compression_level'], quality=self.controls['quality'])
        result.shape, result.dtype, result.ndim = (self.count, *self.shape), torch.float32, 4
        DiskImage._saved_images.add(os.path.join(directory, f"{self.prefix}_\\d{{6}}\\.{fmt}"))
        return result

    def close(self):
        try:
            if self.writer:
                self.writer.shutdown(wait=True, cancel_futures=True)
        finally:
            if self.stage:
                staging_pattern = os.path.join(self.stage.name, f"{self.prefix}_\\d{{6}}\\.{self.controls['format']}")
                DiskImage._saved_images.discard(staging_pattern)
                self.stage.cleanup()


@disk_latent_node(inputs=('samples', 'context_samples'), outputs=(), prefix='VAE Decode VTS (Enhanced)')
class VTS_VAEDecodeEnhanced(VTS_VAEDecodeTiled):
    @classmethod
    def INPUT_TYPES(cls):
        inputs = super().INPUT_TYPES()
        for name in ('tile_size_x', 'tile_size_y', 'temporal_size'):
            inputs['required'][name][1]['min'] = 0
        inputs['required']['tile_size_x'][1]['tooltip'] = 'Pixels. Set either spatial size to zero to disable spatial tiling.'
        inputs['required']['tile_size_y'][1]['tooltip'] = 'Pixels. Set either spatial size to zero to disable spatial tiling.'
        inputs['required']['temporal_size'][1]['tooltip'] = 'Frames. Zero disables temporal tiling.'
        inputs['optional'] = {
            'fast_vae_name': (['None', *folder_paths.get_filename_list('vae')], {'default': 'None', 'tooltip': 'Optional Open-H3 fast decoder weights. Tiles use this decoder throughout.'}),
            'fast_vae_keep_loaded': ('BOOLEAN', {'default': False}),
            'relayvsr_model': ('MODEL',), 'relayvsr_vae': ('VAE',),
            'relayvsr_seed': ('INT', {'default': 0, 'min': 0, 'max': 0xffffffffffffffff, 'control_after_generate': True}),
            'relayvsr_detail': ('FLOAT', {'default': 0.0, 'min': 0.0, 'max': 1.0, 'step': 0.01}),
            'context_samples': ('LATENT',),
            'context_source': (CONTEXT_SOURCES, {'default': 'None'}),
            'context_length': (['22', '5', '39', '56'], {'default': '22'}),
            'enable_merserk': ('BOOLEAN', {'default': False}),
            'merserk_direct_disk_write': ('BOOLEAN', {'default': False, 'tooltip': 'Let a compatible Merserk server write final DiskImage files directly to a shared output folder.'}),
        }
        controls = _merserk_inputs()
        server_type, server_options = controls['server_url']
        controls['server_url'] = (server_type, dict(server_options, default='http://127.0.0.1:7865'))
        factor_type, factor_options = controls['upscaling_factor']
        factor_options = dict(factor_options)
        factor_options['tooltip'] = ('Used only when scaling is enabled and sizing mode is Multiplier. '
                                     'Values above 1 enlarge frames. Values below 1 downscale only with Downscale After Merserk; 1 keeps the original size.')
        controls['upscaling_factor'] = (factor_type, factor_options)
        controls.pop('enable_frame_interpolation', None)
        controls.pop('enable_scaling', None)
        controls.pop('enable_neural_rendering', None)
        controls.pop('webp_lossless', None)  # Decoder quality owns lossless output on every disk route.
        controls.pop('num_workers', None)  # The image output worker count owns disk writes.
        modes, opts = controls['sizing_mode']
        controls['sizing_mode'] = (['None', *modes], dict(opts, default='Scale to Min', tooltip='None skips scaling; neural rendering and interpolation remain independent.'))
        styles, opts = controls['nr_style']
        controls['nr_style'] = (['None', *styles], dict(opts, default='Default', tooltip='None skips neural rendering; scaling and interpolation remain independent.'))
        controls['interpolation_multiplier'] = ([1, 2, 3, 4, 8], {'default': 1, 'tooltip': '1 disables interpolation; higher values insert frames.'})
        inputs['optional'].update({'merserk_' + name: spec for name, spec in controls.items()})
        inputs['optional'].update(context_controls('VAE Decode VTS (Enhanced)'))
        return inputs

    RETURN_TYPES = ('IMAGE', 'VTS_H3_VIDEO_CONTEXT', 'INT', 'VTS_VAE_DECODE_ENHANCED_SETTINGS', 'IMAGE')
    RETURN_NAMES = ('image', 'corrected_video_context', 'actual_interpolation_multiplier', 'settings', 'pre_merserk_image')
    DESCRIPTION = 'Decode with independent spatial and temporal tiling, optional RelayVSR and Merserk, and an optional H3 continuation context.'

    def decode(self, vae, samples, tile_size_x=512, tile_size_y=512, overlap=64,
               temporal_size=64, temporal_overlap=8, fast_vae_name='None', fast_vae_keep_loaded=False,
               relayvsr_model=None, relayvsr_vae=None, relayvsr_seed=0, relayvsr_detail=0.0,
               context_samples=None, context_source='None', context_length='22', enable_merserk=False,
               context_return_type='Tensor', context_output_dir='./tmp/disklatents',
               context_prefix='VAE_Decode_VTS_(Enhanced)', context_start_sequence=0,
               context_compression_level=3, settings=None, **kwargs):
        pre_start = kwargs.pop('pre_merserk_start', 0)
        pre_end = kwargs.pop('pre_merserk_end', -1)
        pre_controls = {name: kwargs.pop('pre_merserk_' + name, spec[1]['default'])
                        for name, spec in get_default_image_output_types('VAE_Decode_Pre_Merserk')['required'].items()}
        pre_controls = ensure_image_output_defaults(pre_controls)
        local = dict(tile_size_x=tile_size_x, tile_size_y=tile_size_y, overlap=overlap,
                     temporal_size=temporal_size, temporal_overlap=temporal_overlap,
                     fast_vae_keep_loaded=fast_vae_keep_loaded, relayvsr_detail=relayvsr_detail,
                     context_source=context_source, context_length=context_length,
                     enable_merserk=enable_merserk, context_compression_level=context_compression_level)
        local.update(kwargs)
        local.update(kwargs.pop('_shared_latent_controls', {}))
        # Old API workflows can still supply the removed switches; a connected bundle wins.
        if kwargs.pop('merserk_enable_scaling', True) is False:
            local['merserk_sizing_mode'] = 'None'
        if kwargs.pop('merserk_enable_neural_rendering', True) is False:
            local['merserk_nr_style'] = 'None'
        effective = _effective_settings(local, settings)
        tile_size_x, tile_size_y, overlap = (effective[k] for k in ('tile_size_x', 'tile_size_y', 'overlap'))
        temporal_size, temporal_overlap = (effective[k] for k in ('temporal_size', 'temporal_overlap'))
        fast_vae_keep_loaded, relayvsr_detail = effective['fast_vae_keep_loaded'], effective['relayvsr_detail']
        context_source, context_length = effective['context_source'], effective['context_length']
        enable_merserk, context_compression_level = effective['enable_merserk'], effective['context_compression_level']
        kwargs.update({k: v for k, v in effective.items() if k.startswith('merserk_') or k in ('format', 'quality', 'compression_level', 'num_workers')})
        options = {name: kwargs.pop('merserk_' + name) for name in _merserk_inputs() if 'merserk_' + name in kwargs}
        options.setdefault('server_url', 'http://127.0.0.1:7865')
        options['enable_scaling'] = options.get('sizing_mode', 'Scale to Min') != 'None'
        options['enable_neural_rendering'] = options.get('nr_style', 'Default') != 'None'
        # The standalone node only accepts its own modes and styles.
        if not options['enable_scaling']:
            options['sizing_mode'] = 'Scale to Min'
        if not options['enable_neural_rendering']:
            options['nr_style'] = 'Default'
        common_values = {name: kwargs.pop(name) for name in merserk_input_types() if name in kwargs}
        common_values['merserk_server_url'] = options.pop('server_url')
        options.update(temporal_options(merserk_settings(common_values)))
        direct_disk_write = options.pop('_direct_disk_write')
        multiplier = int(options.pop('interpolation_multiplier', 1))
        if multiplier not in (1, 2, 3, 4, 8):
            raise ValueError('Merserk interpolation multiplier must be 1, 2, 3, 4 or 8.')
        options['enable_frame_interpolation'] = multiplier > 1
        options['interpolation_multiplier'] = max(2, multiplier)
        kwargs = ensure_image_output_defaults(kwargs)
        latent = samples['samples']
        if getattr(latent, 'is_nested', False):
            latent = latent.unbind()[0]
        if not isinstance(latent, torch.Tensor) or latent.ndim not in (4, 5):
            raise ValueError('Expected image or video latent tensor.')
        fast = fast_vae_name != 'None'
        previous_ref = getattr(self, '_fast_model_ref', None)
        previous = previous_ref() if previous_ref else None
        model = None
        if fast:
            if latent.ndim != 5 or latent.shape[1] != 24:
                raise ValueError('Fast H3 requires H3 video latent [B,24,T,H,W].')
            decoder_class = _fast_decoder_class()
            path = folder_paths.get_full_path_or_raise('vae', fast_vae_name)
            key = (path, os.path.getmtime(path))
            if previous is not None and key != getattr(self, '_fast_model_key', None):
                _offload_fast_model(previous)
            model = sys.modules[decoder_class.__module__]._fast_vae(path)
            self._fast_model_ref, self._fast_model_key = weakref.ref(model), key
            decoder = decoder_class()
            # No connected VAE here: upstream otherwise silently changes backend on OOM.
            decode_piece = lambda piece: decoder.decode({'samples': piece}, fast_vae_name, True, vae=None)[0]
        else:
            if previous is not None:
                _offload_fast_model(previous)
            self._fast_model_ref, self._fast_model_key = None, None
            decode_piece = vae.decode
        try:
            images = _decode_tiles(vae, latent, decode_piece, tile_size_x, tile_size_y, overlap, temporal_size, temporal_overlap, fast)
        finally:
            if model is not None and not fast_vae_keep_loaded:
                _offload_fast_model(model)
        if context_source not in CONTEXT_SOURCES:
            raise ValueError('Unknown context source: %s.' % context_source)
        has_context = context_source != 'None'
        provided = context_source == 'Provided context samples'
        merserk_context = context_source.startswith('Merserk —')
        if merserk_context and not enable_merserk:
            raise ValueError('Merserk context requires Merserk to be enabled.')
        if context_source == 'Merserk — interpolated frames' and multiplier == 1:
            raise ValueError('Interpolated context requires an interpolation multiplier greater than 1.')
        context = context_images = None
        if has_context:
            if str(context_length) not in ('5', '22', '39', '56'):
                raise ValueError('H3 context length must be 5, 22, 39 or 56.')
            if provided and context_samples is None:
                raise ValueError('Provided context samples requires context_samples.')
            video = _context_video(context_samples if provided else samples)
            target = _context_video(context_samples) if context_samples is not None else video
            source_frames = _pixel_frames(int(video.shape[2]))
            frame_count = _context_length(int(context_length), source_frames)
            if provided:
                start = int(video.shape[2]) - _steps_for_frames(frame_count)
                if start % len(FRAME_PER_TOKEN):
                    raise ValueError('Provided H3 context tail must start on the native temporal cycle.')
                context = {'video': video[:, :, start:].detach().clone(), 'frame_count': frame_count, 'source_frames': source_frames}
            elif images.shape != (source_frames, video.shape[3] * 16, video.shape[4] * 16, 3):
                raise ValueError('H3 frames must match the source latent frame count and resolution.')
            elif context_source == 'Decoded frames (before RelayVSR)':
                context_images = images[-frame_count:].clone()
        skip_reasons = []
        if relayvsr_detail == 0:
            skip_reasons.append('detail is zero')
        if relayvsr_model is None:
            skip_reasons.append('MODEL is missing')
        if relayvsr_vae is None:
            skip_reasons.append('VAE is missing')
        if skip_reasons:
            LOG.info('VTS Enhanced: skipping RelayVSR (%s).', ', '.join(skip_reasons))
        else:
            import nodes
            from comfy_extras.nodes_wan import RelayVSRConditioning, VSRDecode
            positive, vsr_latent = RelayVSRConditioning.execute(relayvsr_model, images)
            sampled, = nodes.KSampler().sample(relayvsr_model, relayvsr_seed, 1, 1.0, 'euler', 'simple', positive, positive, vsr_latent, denoise=1.0)
            images, = VSRDecode.execute(relayvsr_vae, sampled, images, relayvsr_detail)
        if context_source == 'Processed frames (before Merserk)':
            context_images = images[-frame_count:].clone()
        capture = _PreparedCapture(len(images), pre_start, pre_end, pre_controls)
        actual = 1
        staged = None
        # This tail contains only selected, pre-codec frames at continuation resolution.
        tail_frames = []
        try:
            if pre_controls['return_type'] == 'DiskImage' and kwargs['return_type'] == 'DiskImage':
                final_prefix, final_start = resolve_list_mapped_output_identity(kwargs['prefix'], kwargs['start_sequence'])
                final_format = kwargs['format'].lower().replace('jpeg', 'jpg')
                pre_format = pre_controls['format'].lower().replace('jpeg', 'jpg')
                same_destination = (os.path.realpath(kwargs['output_dir']) == os.path.realpath(pre_controls['output_dir'])
                                    and final_prefix == capture.prefix and final_format == pre_format)
                max_final_count = ((len(images) - 1) * multiplier + 1) if enable_merserk else len(images)
                if (same_destination and final_start <= capture.sequence + capture.count - 1
                        and capture.sequence <= final_start + max_final_count - 1):
                    raise ValueError('Pre-Merserk and final DiskImage filenames overlap; choose a different prefix, directory or sequence.')
            if enable_merserk:
                # Before Send retains the historical multiplier bypass; After Merserk can shrink.
                if (options.get('enable_scaling', True) and options.get('sizing_mode', 'Scale to Min') == 'Multiplier'
                        and (float(options.get('upscaling_factor', 1.0)) == 1.0 or
                             (not options['_downscale_after_merserk'] and float(options.get('upscaling_factor', 1.0)) < 1.0))):
                    options['enable_scaling'] = False
                original_count = len(images)
                model_management.throw_exception_if_processing_interrupted()
                if kwargs['return_type'] == 'DiskImage':
                    prefix, start = resolve_list_mapped_output_identity(kwargs['prefix'], kwargs['start_sequence'])
                    # The final image output's worker setting controls the bounded writer.
                    options['num_workers'] = min(16, max(0, kwargs['num_workers']))
                    quality = kwargs['quality']
                    disk_quality = (101 if kwargs['format'].lower() == 'webp' else 95) if quality is None else quality
                    options.update(output_dir=kwargs['output_dir'], prefix=prefix, start_sequence=start,
                                   format=kwargs['format'], quality=disk_quality,
                                   compression_level=kwargs['compression_level'],
                                   webp_lossless=quality is None, _enhanced_output=True,
                                   _direct_disk_write=direct_disk_write)
                def select_tail():
                    # Retry selection follows the effective multiplier, not the
                    # originally requested interpolation setting.
                    tail_frames.clear()
                    if not (kwargs['return_type'] == 'DiskImage' and merserk_context):
                        return
                    expected_multiplier = multiplier if original_count > 1 else 1
                    expected_output = (original_count - 1) * expected_multiplier + 1
                    if context_source == 'Merserk — original frames':
                        first_selected = max(0, original_count - frame_count) * expected_multiplier
                        selected_stride = expected_multiplier
                    else:
                        first_selected = max(0, expected_output - frame_count)
                        selected_stride = 1
                    def observe(index, frame):
                        if index == 0:
                            tail_frames.clear()
                        if index < first_selected or (index - first_selected) % selected_stride:
                            return
                        tensor = (frame.detach().clone().unsqueeze(0) if isinstance(frame, torch.Tensor)
                                  else torch.from_numpy(np.array(frame, dtype=np.float32) / 255).unsqueeze(0))
                        if tensor.shape[1:3] != (target.shape[3] * 16, target.shape[4] * 16):
                            tensor = _resize(tensor, target.shape[4] * 16, target.shape[3] * 16)
                        tail_frames.append(tensor[0])
                    options['_frame_observer'] = observe
                    if direct_disk_write:
                        options['_direct_tail_indices'] = list(range(first_selected, expected_output, selected_stride))

                options['_prepared_frame_observer'] = capture.observe
                def run_merserk():
                    capture.reset()
                    select_tail()
                    return VTSMerserkTemporalEnhance().enhance_with_multiplier(images, return_type=kwargs['return_type'], **options)

                try:
                    try:
                        result_images, actual = run_merserk()
                    except MerserkInterpolationUnavailable:
                        if multiplier == 1:
                            raise
                        LOG.warning('Merserk frame generation is unavailable; retrying without interpolation on the configured server.')
                        multiplier = 1
                        options['enable_frame_interpolation'] = False
                        result_images, actual = run_merserk()
                except MerserkStartupError as exc:
                    LOG.warning('Merserk could not start (%s); continuing with incoming frames.', exc)
                    multiplier = 1
                    options.update(enable_frame_interpolation=False, enable_scaling=False,
                                   enable_neural_rendering=False, _direct_disk_write=False)
                    # The disk path streams the existing frames through its local
                    # writer; Tensor can retain the incoming batch directly.
                    if kwargs['return_type'] == 'DiskImage':
                        result_images, actual = run_merserk()
                    else:
                        capture.reset()
                        result_images, actual = images, 1
                # A local passthrough or a startup fallback can return the input directly.
                if not capture.seen:
                    capture.use_input(images)
                if kwargs['return_type'] == 'DiskImage':
                    staged = result_images
                    del images
                    output_count = len(staged)
                else:
                    images = result_images
                    output_count = len(images)
                if output_count != (original_count - 1) * actual + 1:
                    raise ValueError('Merserk returned an inconsistent frame count.')
                if staged is not None and merserk_context and actual != (multiplier if original_count > 1 else 1):
                    raise ValueError('Merserk returned an unexpected interpolation multiplier for context.')
            if not enable_merserk:
                capture.use_input(images)
            if has_context and not provided:
                if merserk_context:
                    if staged is not None:
                        context_images = torch.stack(tail_frames) if tail_frames else None
                        tail_frames.clear()
                    else:
                        stride = actual if context_source == 'Merserk — original frames' else 1
                        context_images = images[::stride][-frame_count:].clone()
                if context_images is None or len(context_images) != frame_count:
                    raise ValueError('Selected context source has too few frames.')
                if context_images.shape[1:3] != (target.shape[3] * 16, target.shape[4] * 16):
                    context_images = _resize(context_images, target.shape[4] * 16, target.shape[3] * 16)
                model_management.throw_exception_if_processing_interrupted()
                encoded = vae.encode(context_images)
                expected = (1, 24, _steps_for_frames(frame_count), *target.shape[3:])
                if not isinstance(encoded, torch.Tensor) or tuple(encoded.shape) != expected:
                    raise ValueError('H3 VAE context encoding must produce latent shape %s.' % (expected,))
                context = {'video': encoded.detach().clone(), 'frame_count': frame_count, 'source_frames': source_frames}
            context = store_context(context, context_return_type, context_output_dir, context_prefix, context_start_sequence, context_compression_level)
            if kwargs['return_type'] == 'Tensor':
                return images, context, actual, effective, capture.finish()
            if staged is not None:
                # Publish only after context succeeds; each staged file stays on the same filesystem.
                directory = kwargs['output_dir']
                for index in range(len(staged)):
                    filename = f"{prefix}_{start + index:06d}.{staged.format}"
                    os.replace(os.path.join(staged.output_dir, filename), os.path.join(directory, filename))
                result = DiskImage(prefix=prefix, start_sequence=start, number_of_images=len(staged),
                                   output_dir=directory, format=staged.format, image=None,
                                   compression_level=kwargs['compression_level'], quality=kwargs['quality'])
                result.shape, result.dtype, result.ndim = staged.shape, staged.dtype, staged.ndim
                DiskImage._saved_images.add(os.path.join(directory, f"{prefix}_\\d{{6}}\\.{kwargs['format']}"))
                model_management.soft_empty_cache()
                return result, context, actual, effective, capture.finish()
            prefix, start = resolve_list_mapped_output_identity(kwargs['prefix'], kwargs['start_sequence'])
            paths = save_images(image=images, prefix=prefix, start_sequence=start, output_dir=kwargs['output_dir'], format=kwargs['format'], num_workers=kwargs['num_workers'], compression_level=kwargs['compression_level'], quality=kwargs['quality'])
            result = DiskImage(prefix=prefix, start_sequence=start, number_of_images=len(paths), output_dir=kwargs['output_dir'], format=kwargs['format'], image=images, compression_level=kwargs['compression_level'], quality=kwargs['quality'])
            model_management.soft_empty_cache()
            return result, context, actual, effective, capture.finish()
        finally:
            capture.close()
            if staged is not None:
                shutil.rmtree(staged.output_dir, ignore_errors=True)



# Append after the latent decorator's controls to keep existing widget positions.
_enhanced_inputs = VTS_VAEDecodeEnhanced.INPUT_TYPES.__func__
@classmethod
def _inputs_with_gpu_stabilization(cls):
    inputs = _enhanced_inputs(cls)
    inputs['optional']['merserk_gpu_stabilization'] = ('BOOLEAN', {
        'default': False, 'tooltip': 'Experimental: use GPU temporal stabilization when supported. Merserk falls back to CPU stabilization if unavailable.'})
    inputs['optional']['merserk_frame_limit'] = ('INT', {
        'default': 10, 'min': 0, 'tooltip': 'Maximum source frames in flight. 0 uses server and connection backpressure without a client frame limit.'})
    inputs['optional']['merserk_gpu_interpolation_motion'] = ('BOOLEAN', {
        'default': False, 'tooltip': 'Experimental: request OpenCV OpenCL for interpolation motion estimation. OpenCV may fall back to CPU internally; this is separate from GPU stabilization.'})
    inputs['optional']['settings'] = ('VTS_VAE_DECODE_ENHANCED_SETTINGS',)
    inputs['optional']['merserk_downscaling'] = (['Downscale Before Send', 'Downscale After Merserk'], {
        'default': 'Downscale Before Send', 'display_name': 'Downscaling',
        'tooltip': 'Before Send keeps the existing resize and crop behavior. After Merserk sends the full frame and applies resize and crop after processing when either target axis shrinks, including mixed shrink and enlargement.'})
    inputs['optional']['merserk_png_encode_workers'] = ('INT', {
        'default': 2, 'min': 1, 'step': 1, 'tooltip': 'Concurrent PNG encoders for Merserk uploads.'})
    inputs['optional']['merserk_upload_format'] = (['PNG', 'Uncompressed'], {
        'default': 'PNG', 'tooltip': 'Upload PNG or uncompressed RGB/RGBA frames to a compatible Merserk server.'})
    inputs['optional']['merserk_upload_chunk_mib'] = ('FLOAT', {
        'default': 0.25, 'min': 0.001, 'max': 16.0, 'step': 0.001,
        'tooltip': 'Maximum upload chunk size in MiB. Non-default values require a compatible Merserk server.'})
    inputs['optional']['pre_merserk_start'] = ('INT', {'default': 0, 'min': -9007199254740991, 'tooltip': 'First frame, zero-based; negative indices count back from the last frame.'})
    inputs['optional']['pre_merserk_end'] = ('INT', {'default': -1, 'min': -9007199254740991, 'tooltip': 'Last frame, inclusive; negative indices count from the end. If before start, the range wraps once.'})
    for name, spec in get_default_image_output_types('VAE_Decode_Pre_Merserk')['required'].items():
        inputs['optional']['pre_merserk_' + name] = spec
    # Reuse shared definitions without changing the established widget order.
    for name, spec in merserk_input_types().items():
        if name in inputs['optional']:
            inputs['optional'][name] = spec
    return inputs
VTS_VAEDecodeEnhanced.INPUT_TYPES = _inputs_with_gpu_stabilization

# Only processing and encoding controls travel between nodes. In particular, model
# selection, seeds, output destinations and storage types stay local.
SHARED_SETTINGS = (
    'tile_size_x', 'tile_size_y', 'overlap', 'temporal_size', 'temporal_overlap',
    'fast_vae_keep_loaded', 'relayvsr_detail', 'context_source', 'context_length',
    'context_compression_level', 'latent_device_policy', 'latent_device',
    'enable_merserk', 'merserk_direct_disk_write', 'merserk_server_url',
    'format', 'num_workers', 'compression_level', 'quality',
    'merserk_upscaling_factor', 'merserk_nr_passes', 'merserk_nr_style', 'merserk_nr_intensity',
    'merserk_local_tone_strength', 'merserk_local_structure_strength', 'merserk_skin_structure_strength',
    'merserk_automatic_mask', 'merserk_nr_color_strength', 'merserk_tone_preservation',
    'merserk_face_skin_protection', 'merserk_grain_preservation', 'merserk_shimmer_suppression',
    'merserk_timeout_seconds', 'merserk_sizing_mode', 'merserk_smallMaxSize', 'merserk_largeMaxSize',
    'merserk_divisible_by', 'merserk_crop', 'merserk_scale_type', 'merserk_vsr_quality',
    'merserk_interpolation_multiplier', 'merserk_gpu_stabilization',
    'merserk_frame_limit', 'merserk_gpu_interpolation_motion', 'merserk_downscaling',
    'merserk_png_encode_workers', 'merserk_upload_format', 'merserk_upload_chunk_mib',
)


def _shared_specs():
    schema = VTS_VAEDecodeEnhanced.INPUT_TYPES()
    controls = {**schema['required'], **schema['optional']}
    return {key: controls[key] for key in SHARED_SETTINGS}


def _effective_settings(local, linked=None):
    specs = _shared_specs()
    defaults = {key: spec[1].get('default', spec[0][0] if isinstance(spec[0], list) else None)
                for key, spec in specs.items()}
    defaults.update({key: local[key] for key in SHARED_SETTINGS if key in local})
    if linked is not None:
        legacy_optional = {'merserk_downscaling', 'merserk_png_encode_workers', 'merserk_upload_format', 'merserk_upload_chunk_mib'}
        if not isinstance(linked, dict) or not (set(SHARED_SETTINGS) - legacy_optional <= set(linked) <= set(SHARED_SETTINGS)):
            raise ValueError('Invalid VAE Decode VTS (Enhanced) settings bundle.')
        defaults.update(linked)
        # Missing newer fields use their schema defaults, not local values.
        for key in legacy_optional - set(linked):
            defaults[key] = specs[key][1]['default']
    return defaults


class VTS_VAEDecodeEnhancedSettings:
    @classmethod
    def INPUT_TYPES(cls):
        specs = _shared_specs()
        # Older API workflows omit the newly added control.
        workers = specs.pop('merserk_png_encode_workers')
        upload_format = specs.pop('merserk_upload_format')
        upload_chunk = specs.pop('merserk_upload_chunk_mib')
        return {'required': specs, 'optional': {'merserk_png_encode_workers': workers, 'merserk_upload_format': upload_format, 'merserk_upload_chunk_mib': upload_chunk}}

    RETURN_TYPES = ('VTS_VAE_DECODE_ENHANCED_SETTINGS',)
    RETURN_NAMES = ('settings',)
    FUNCTION = 'build'
    CATEGORY = 'VTS/latent'
    DESCRIPTION = 'Shared processing and encoding settings for VAE Decode VTS (Enhanced).'

    def build(self, **kwargs):
        return (_effective_settings(kwargs),)


# The latent wrapper materializes inputs before decode, so apply shared device
# settings before it runs and forward the effective values to the output bundle.
_latent_decode = VTS_VAEDecodeEnhanced.decode
def _decode_with_shared_latent_controls(self, *args, **kwargs):
    specs = _shared_specs()
    names = ('latent_device_policy', 'latent_device')
    controls = {name: kwargs.get(name, specs[name][1]['default']) for name in names}
    linked = kwargs.get('settings')
    if linked is not None:
        effective = _effective_settings({}, linked)
        controls = {name: effective[name] for name in names}
    kwargs.update(controls)
    kwargs['_shared_latent_controls'] = controls
    return _latent_decode(self, *args, **kwargs)
VTS_VAEDecodeEnhanced.decode = _decode_with_shared_latent_controls


NODE_CLASS_MAPPINGS = {'VTS VAE Decode Enhanced': VTS_VAEDecodeEnhanced,
                       'VTS VAE Decode Enhanced Settings': VTS_VAEDecodeEnhancedSettings}
NODE_DISPLAY_NAME_MAPPINGS = {'VTS VAE Decode Enhanced': 'VAE Decode VTS (Enhanced)',
                              'VTS VAE Decode Enhanced Settings': 'VAE Decode VTS (Enhanced) Settings'}
