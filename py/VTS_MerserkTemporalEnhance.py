"""Ordered lossless image streaming through Merserk temporal enhancement."""
import io
import json
import logging
import math
import os
import shutil
import secrets
import subprocess
from contextlib import contextmanager
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from collections import deque
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidURI

import folder_paths
from comfy import model_management
from comfy.utils import ProgressBar

import_dir = os.path.join(os.path.dirname(__file__), "vtsUtils")
if import_dir not in sys.path:
    sys.path.append(import_dir)
from vtsUtils import DiskImage, vtsImageTypes
from vts_websocket import connect, WebSocketSendTimeout
from vts_image_sizing import ScaleToMinDimensions
from vts_merserk_settings import merserk_input_types, merserk_settings, temporal_options

CHUNK_BYTES = 256 * 1024
LOG = logging.getLogger(__name__)


class MerserkServerError(RuntimeError):
    def __init__(self, message, code=None):
        super().__init__('Merserk: ' + message)
        self.message = message
        self.code = code


class MerserkStartupError(RuntimeError):
    """The remote service could not be reached or started before upload."""


class MerserkStartupTimeout(MerserkStartupError, TimeoutError):
    """The service did not become ready before the deadline."""


class MerserkInterpolationUnavailable(MerserkStartupError):
    """The remote service reported frame generation unavailable before upload."""


def _windows_path(path):
    # The probe proves that both processes see the same directory, even when
    # a syntactically valid mapping refers to a different filesystem.
    if os.name == "nt":
        return str(path)
    return subprocess.run(["wslpath", "-w", str(path)], check=True,
                          capture_output=True, text=True, timeout=5).stdout.strip()


@contextmanager
def _sequence_connection(url, setup, direct, stage, timeout):
    options = dict(send_timeout=timeout, open_timeout=min(30, timeout), close_timeout=2,
                   max_size=CHUNK_BYTES + 1024, max_queue=2, compression=None, proxy=None)
    if direct:
        confirmed = False
        try:
            with connect(url, **dict(options, open_timeout=min(5, timeout))) as candidate:
                candidate.send(json.dumps(dict(setup, version=3, direct_output=direct,
                                               enable_frame_interpolation=setup.get('enable_frame_interpolation', False),
                                               interpolation_multiplier=setup.get('interpolation_multiplier', 2))))
                ready = VTSMerserkTemporalEnhance._message(candidate, time.monotonic() + min(5, timeout))
                if ready != {'type': 'direct_ready', 'version': 3}:
                    raise ValueError('Direct output preflight was not accepted.')
                token = direct['probe'].encode('ascii')
                # Bound both reads and confirm this is still our staging directory.
                with (stage / '.vts-probe').open('rb') as marker:
                    owned = marker.read(33) == token
                with (stage / '.vts-reply').open('rb') as reply:
                    matched = reply.read(33) == token
                if not owned or not matched:
                    raise ValueError('Direct output probe did not match.')
                # Treat a failed confirm send as ambiguous: the server may have received it.
                confirmed = True
                candidate.send(json.dumps({'type': 'direct_confirm'}))
                # After confirmation, all errors belong to the actual job; never
                # silently run it a second time through the legacy protocol.
                LOG.info('Merserk direct disk output accepted.')
                yield candidate, True
                return
        except Exception:
            # Only pre-confirm failures may start a fresh legacy connection.
            if confirmed:
                raise
            model_management.throw_exception_if_processing_interrupted()
            LOG.info('Merserk direct disk output preflight failed; using streamed output. Check server support and shared-folder access.')
        # Discard everything created by this proven-owned preflight before fallback.
        shutil.rmtree(stage)
        stage.mkdir()
    opened = False
    try:
        with connect(url, **options) as socket:
            socket.send(json.dumps(setup))
            opened = True
            yield socket, False
    except (OSError, TimeoutError, ConnectionClosed, InvalidHandshake, InvalidURI) as exc:
        if opened:
            raise
        raise MerserkStartupError('Could not connect to the configured Merserk service.') from exc


class MerserkWorkerRestarted(RuntimeError):
    pass


class VTSMerserkTemporalEnhance(ScaleToMinDimensions):
    @classmethod
    def INPUT_TYPES(cls):
        strength = {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}
        inputs = {"required": {
            "images": ("IMAGE", {"tooltip": "Ordered RGB/RGBA IMAGE batch or VTS DiskImage sequence with matching dimensions. Merserk preserves neural history between frames and resets it at scene cuts. Original frame order is preserved; optional interpolation inserts extra frames between them. Transport preserves 8-bit pixels, not HDR or arbitrary floating-point values."}),
            "server_url": ("STRING", {"default": "http://127.0.0.1:7865", "tooltip": "Address of your Merserk server. Required for neural enhancement, enlargement or frame interpolation; local downscaling and bypass work without it."}),
            "return_type": (["Input", "Tensor", "DiskImage"], {"default": "Input", "tooltip": "Input keeps the input storage type. Tensor returns a normal IMAGE batch held in RAM. DiskImage saves only the final images on this ComfyUI machine and returns their file references, which is more memory-efficient for large batches."}),
            "upscaling_factor": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 16384.0, "step": 0.05, "tooltip": "Used only when scaling is enabled and sizing_mode is Multiplier. Multiplies width and height: 2 doubles each side, 1 keeps the size, and 0.5 halves each side. Dimensions are rounded to even pixels. Enlargement uses RTX VSR; reduction uses Lanczos."}),
            "nr_passes": ("INT", {"default": 1, "min": 1, "max": 4, "tooltip": "Native Merserk neural passes per source frame, before interpolation. Generated frames are not neurally processed again. More passes can strengthen enhancement and cost more processing time; more is not always better. Temporal history is retained across successive frames. There is no outer iteration loop."}),
            "nr_style": (["Default", "Natural", "Cinematic"], {"tooltip": "Overall look requested from the neural model. Default uses its standard style; Natural aims for a more restrained look; Cinematic aims for a more stylized look. The visible difference depends on the image and model. Ignored when neural rendering is disabled."}),
            "nr_intensity": ("FLOAT", dict(strength, tooltip="Overall neural enhancement strength. Lower values reduce the requested effect; 1 is the standard setting. Higher values request a stronger effect, but the model may limit the response, so 2 is not guaranteed to look twice as strong. Use enable_neural_rendering to bypass enhancement completely.")),
            "local_tone_strength": ("FLOAT", dict(strength, tooltip="Strength of local tone changes: how the model adjusts brightness and contrast within parts of the image. Lower values request less tonal change; higher values can reshape lighting and contrast more strongly. 1 is the standard setting. Tone Preservation can bring the final tone back toward the source.")),
            "local_structure_strength": ("FLOAT", dict(strength, tooltip="Strength of local detail and texture reconstruction, such as edges, hair and surface detail. Lower values request less reconstruction; higher values request stronger detail changes and can change the original texture. 1 is the standard setting. This is neural reconstruction, not a conventional sharpening filter.")),
            "skin_structure_strength": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 2.0, "step": 0.05, "tooltip": "Skin and pore reconstruction inside the automatic skin mask. -1 uses the native/model default, not negative sharpening. 0 is the lowest manual strength; positive values up to 2 request stronger skin reconstruction. Intermediate negative values are not documented as a smoothing scale: use -1 for the default or 0-2 for manual control. Requires automatic_mask=True; this node does not switch it on automatically."}),
            "automatic_mask": ("BOOLEAN", {"default": False, "tooltip": "Let the neural model identify skin regions so Skin Structure Strength can act on them. Enable this when adjusting skin structure. With it off, changing skin structure has no useful targeted effect. This is model-generated skin masking, not a custom mask input."}),
            "nr_color_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How much of the neural result's colour is kept in the final blend. 0 keeps the source colour while allowing detail changes; 1 keeps the full neural colour contribution. Values between them blend the two. Pair 0 with Tone Preservation 1 for a detail-focused result."}),
            "tone_preservation": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How strongly the final blend keeps the original brightness and contrast. 0 adds no tone preservation; 1 gives maximum source-tone preservation while allowing neural detail changes. This preserves source tone, whereas Local Tone Strength controls the tone changes requested from the model."}),
            "face_skin_protection": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Reduce neural changes in detected face/skin regions to keep them closer to the original. 0 adds no extra protection; 1 gives the strongest protection. This limits the final effect on faces, whereas Skin Structure Strength controls the requested skin reconstruction."}),
            "grain_preservation": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "How strongly to preserve fine source grain/noise through the final blend. 0 adds no extra grain preservation; 1 gives maximum preservation. Higher values can retain a film-like texture, but can also retain unwanted source noise."}),
            "shimmer_suppression": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": "Stabilize model-created detail using motion between successive frames. 0 disables the extra shimmer filter; 1 requests strongest stabilization. Higher values can reduce flicker but may smear detail if motion is estimated poorly. Neural history still uses scene-cut resets. Ignored when neural rendering is disabled."}),
            "output_dir": ("STRING", {"default": "", "tooltip": "Used only for DiskImage output. Folder on this ComfyUI machine, not the Merserk server. Blank uses ComfyUI output/merserk_temporal. Each run creates its own subfolder containing only the final images in the selected disk format."}),
            "timeout_seconds": ("INT", {"default": 600, "min": 1, "tooltip": "Maximum wait for a server response or one enhanced frame. Queue status messages keep the readiness wait alive while other jobs finish; the limit still applies during rendering. Increase for large frames or high NR Passes. A timeout closes this stream and cancels its GPU job. Connection setup is capped at 30 seconds."}),
        }, "optional": {
            "enable_scaling": ("BOOLEAN", {"default": True, "tooltip": "Enable resizing using the sizing controls below. Enlargement uses RTX VSR once; reduction uses local Lanczos before enhancement. Off preserves the input dimensions and ignores sizing/crop controls. Neural enhancement can still run."}),
            "enable_neural_rendering": ("BOOLEAN", {"default": True, "tooltip": "Apply temporally consistent Neuroframe enhancement after any resizing. Off skips all neural controls and NR Passes, but scaling can still run. With scaling and interpolation also off, images pass through, converting storage type only if requested."}),
            "sizing_mode": (["Scale to Min", "Multiplier"], {"default": "Scale to Min", "tooltip": "Scale to Min uses the two side sizes, scale_type and divisible_by rules from VTS Scale To Min. Multiplier uses upscaling_factor to resize both sides proportionally. Used only when Enable Scaling is on."}),
            "smallMaxSize": ("INT", {"default": 512, "min": 0, "max": 16384, "step": 1, "tooltip": "Smaller side target/limit in pixels for Scale to Min mode. Together with largeMaxSize and scale_type it determines output dimensions. The two values are sorted automatically, so entering them backwards is fine. For a 16:9 landscape image, 720 and 1280 typically give 1280 x 720."}),
            "largeMaxSize": ("INT", {"default": 512, "min": 0, "max": 16384, "step": 1, "tooltip": "Larger side target/limit in pixels for Scale to Min mode. The two side values are sorted automatically, so this may be entered smaller than smallMaxSize. Its exact role depends on scale_type; max uses this larger value as the longest output side."}),
            "divisible_by": ("INT", {"default": 2, "min": 0, "max": 512, "step": 1, "tooltip": "Scale to Min only: round each calculated dimension down to a multiple of this number. For example, 1001 becomes 1000 with 8. Use 0 or 1 to disable rounding. Rounding can slightly change aspect ratio; choose sizes large enough that neither side becomes zero."}),
            "crop": (["disabled", "center"], {"default": "disabled", "tooltip": "When scaling, center removes image edges to match the target aspect ratio before resizing. Disabled keeps all content but stretches it if the target aspect ratio differs. For a wide image resized to a square, center cuts off the left/right edges; disabled squeezes the width. No borders are added."}),
            "scale_type": (["small", "large", "max"], {"default": "small", "tooltip": "Scale to Min only. small fits the image within the short/long side limits, largely preserving aspect ratio. large uses both side sizes as the output dimensions, which may change aspect ratio. max sets the longest side to the larger limit and calculates the other proportionally. Divisibility rounding applies afterwards."}),
            "vsr_quality": (["Low", "Medium", "High", "Ultra"], {"default": "Ultra", "tooltip": "RTX VSR quality for enlargement, whether or not neural enhancement follows. Low is lighter; Ultra requests the highest quality and may take longer. This changes upscaling quality, not output dimensions or neural pass counts. Ignored when no enlargement is needed."}),
            "enable_frame_interpolation": ("BOOLEAN", {"default": False, "tooltip": "Insert intermediate frames after resizing and temporal enhancement, inside the same Merserk stream. Each source is uploaded once. Off preserves the original frame count. A single input frame needs no interpolation."}),
            "interpolation_multiplier": ([2, 3, 4, 8], {"default": 2, "tooltip": "2x adds 1 frame per pair; 4x adds 3; 8x adds 7. 3x adds 2 at 37.5% and 62.5%, not exact thirds, and costs roughly as much as 8x. Output count = (input count - 1) x multiplier + 1. Set downstream video FPS to source FPS x multiplier for the intended playback rate. Scene cuts repeat nearby enhanced originals. Ignored when interpolation is off."}),
            "format": (["png", "webp", "jpg"], {"default": "png", "tooltip": "DiskImage output only: PNG, WebP or JPEG. WebP is lossless by default and can be made lossy. JPEG composites transparency onto white. Network transport always uses lossless PNG."}),
            "compression_level": ("INT", {"default": 1, "min": 0, "max": 9, "tooltip": "Disk PNG compression 0-9; WebP encoder method 0-6 (values above 6 use 6). Ignored for JPEG and Tensor. Network PNG uses fast compression 1."}),
            "prefix": ("STRING", {"default": "frame", "tooltip": "DiskImage output only: filename prefix, not a folder. The default produces frame_000000.png, frame_000001.png, and so on."}),
            "start_sequence": ("INT", {"default": 0, "min": 0, "tooltip": "DiskImage output only: first filename number. Changes filenames only, without skipping frames or changing interpolation timing."}),
            "quality": ("INT", {"default": 95, "min": 1, "max": 101, "tooltip": "Disk JPEG or WebP quality 1-100. 101 selects lossless WebP and JPEG uses 100. Ignored for PNG and network transport."}),
            "webp_lossless": ("BOOLEAN", {"default": True, "tooltip": "Save WebP without losing pixels or alpha by default. Off uses the selected lossy WebP quality; Quality 101 always saves lossless WebP."}),
            "num_workers": ("INT", {"default": 1, "min": 0, "max": 16, "tooltip": "Parallel disk writers. 0 saves synchronously; queued frames are bounded by this value. More workers can use more RAM. Temporal processing remains ordered."}),
        }}
        # Append controls to preserve older workflow widget positions.
        controls = merserk_input_types()
        controls.pop("merserk_server_url")
        inputs["optional"].update(controls)
        inputs["optional"]["settings"] = ("VTS_VAE_DECODE_ENHANCED_SETTINGS", {"tooltip": "Optional Enhanced settings bundle; only its Merserk controls apply to this node."})
        return inputs

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "actual_interpolation_multiplier")
    FUNCTION = "enhance_with_multiplier"
    CATEGORY = "VTS/video"
    DESCRIPTION = "Temporal neural enhancement of ordered images with optional RTX VSR scaling and DLSS frame interpolation. One server stream, lossless PNG transport and bounded streaming buffers. No outer iterations, video files or HDR."

    @staticmethod
    def _receive(socket, deadline):
        while True:
            model_management.throw_exception_if_processing_interrupted()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Merserk temporal enhancement timed out.")
            try:
                return socket.recv(timeout=min(.25, remaining))
            except WebSocketSendTimeout:
                raise
            except TimeoutError:
                continue

    @classmethod
    def _message(cls, socket, deadline):
        raw = cls._receive(socket, deadline)
        if not isinstance(raw, str):
            raise ValueError("Expected a Merserk sequence message.")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("Invalid Merserk sequence message.")
        if value.get("type") == "error":
            if value.get("code") == "NEURAL_WORKER_RESTARTED":
                raise MerserkWorkerRestarted(value.get("message", "Neural worker restarted"))
            raise MerserkServerError(value.get("message", "sequence failed"), value.get("code"))
        return value

    @classmethod
    def _ready(cls, socket, timeout_seconds):
        # Queue heartbeats extend the readiness wait, never a rendering timeout.
        while True:
            try:
                message = cls._message(socket, time.monotonic() + timeout_seconds)
            except MerserkServerError as exc:
                reason = str(exc.message).splitlines()[0][:200] if str(exc.message).splitlines() else 'Sequence startup failed.'
                if reason.startswith('DLSS Frame Generation is unavailable'):
                    raise MerserkInterpolationUnavailable('Merserk: ' + reason) from exc
                raise MerserkStartupError('Merserk: ' + reason) from exc
            if message.get("type") != "queued":
                return message
            position = message.get("position")
            if isinstance(position, bool) or not isinstance(position, int) or position < 1:
                raise ValueError("Invalid Merserk queue status.")

    def enhance(self, *args, **kwargs):
        for attempt in range(2):
            try:
                return self._enhance_once(*args, **kwargs)
            except MerserkWorkerRestarted:
                if attempt:
                    raise
                model_management.throw_exception_if_processing_interrupted()
                # The failed attempt cleans its own partial output. Replay every
                # original frame so VSR, scene detection and NR history agree.

    def enhance_with_multiplier(self, images, **options):
        # Only Merserk settings travel from the Enhanced decoder bundle.
        linked = options.pop("settings", None)
        if linked is not None:
            if not isinstance(linked, dict):
                raise ValueError("Invalid VAE Decode VTS (Enhanced) settings bundle.")
            schema = self.INPUT_TYPES()
            names = set(schema["required"]) | set(schema["optional"])
            transport = merserk_input_types()
            for key, value in linked.items():
                if not key.startswith("merserk_"):
                    continue
                name = key[len("merserk_"):]
                if key in transport:
                    if name == "server_url":
                        options["server_url"] = value
                    else:
                        options[key] = value
                elif name in names:
                    options[name] = value
            if linked.get("merserk_sizing_mode") == "None":
                options["enable_scaling"] = False
                options["sizing_mode"] = "Scale to Min"
            elif "merserk_sizing_mode" in linked:
                options["enable_scaling"] = True
            if linked.get("merserk_nr_style") == "None":
                options["enable_neural_rendering"] = False
                options["nr_style"] = "Default"
            elif "merserk_nr_style" in linked:
                options["enable_neural_rendering"] = True
            if "merserk_interpolation_multiplier" in linked:
                factor = linked["merserk_interpolation_multiplier"]
                if type(factor) is not int or factor not in (1, 2, 3, 4, 8):
                    raise ValueError("Invalid Merserk interpolation multiplier.")
                options["enable_frame_interpolation"] = factor > 1
                options["interpolation_multiplier"] = max(2, factor)
        # Public widget names coexist with the private adapter API.
        public = {key: options.pop(key) for key in list(options) if key.startswith("merserk_")}
        if public:
            shared = merserk_settings(public)
            if "server_url" in options:
                shared["server_url"] = options["server_url"]
            for key, value in temporal_options(shared).items():
                options.setdefault(key, value)
        # The graph shares the two-worker default; legacy Python callers retain three.
        options.setdefault("_png_encode_workers", 2)
        result = self.enhance(images, **options)[0]
        source_count, result_count = len(images), len(result)
        if source_count == 1:
            if result_count != 1:
                raise ValueError("Merserk returned an inconsistent frame count.")
            actual = 1
        else:
            actual, remainder = divmod(result_count - 1, source_count - 1)
            if remainder or actual < 1:
                raise ValueError("Merserk returned an inconsistent frame count (non-integral interpolation multiplier).")
        return result, actual

    def _enhance_once(self, images, server_url="http://127.0.0.1:7865", return_type="Input",
                upscaling_factor=1.0, nr_passes=1, nr_style="Default", nr_intensity=1.0,
                local_tone_strength=1.0, local_structure_strength=1.0, skin_structure_strength=-1.0,
                automatic_mask=False, nr_color_strength=1.0, tone_preservation=0.0,
                face_skin_protection=0.0, grain_preservation=0.0, shimmer_suppression=.7,
                output_dir="", timeout_seconds=600, enable_scaling=True, enable_neural_rendering=True,
                sizing_mode="Scale to Min", smallMaxSize=512, largeMaxSize=512, divisible_by=2,
                crop="disabled", scale_type="small", vsr_quality="Ultra",
                enable_frame_interpolation=False, interpolation_multiplier=2,
                format="png", quality=95, compression_level=1, prefix="frame",
                start_sequence=0, num_workers=1, webp_lossless=True,
                _frame_observer=None, _enhanced_output=False, _direct_disk_write=False,
                _direct_tail_indices=None, gpu_stabilization=False, frame_limit=10,
                gpu_interpolation_motion=False, _downscale_after_merserk=False, _png_encode_workers=3, _upload_format="PNG", _upload_chunk_mib=0.25,
                _independent_iterations=None, _preserve_originals=False, _prepared_frame_observer=None):
        if _independent_iterations is not None and (type(_independent_iterations) is not int or _independent_iterations < 1):
            raise ValueError("Independent iterations must be a positive integer.")
        if (isinstance(_upload_chunk_mib, bool) or not isinstance(_upload_chunk_mib, (int, float))
                or not math.isfinite(_upload_chunk_mib) or not 0.001 <= _upload_chunk_mib <= 16):
            raise ValueError('Merserk upload chunk size must be finite and between 0.001 and 16 MiB.')
        upload_chunk_bytes = round(_upload_chunk_mib * 1024 * 1024)
        if _upload_format not in ("PNG", "Uncompressed"):
            raise ValueError("Unknown Merserk upload format.")
        raw_upload = _upload_format == "Uncompressed"
        if isinstance(_png_encode_workers, bool) or not isinstance(_png_encode_workers, int) or _png_encode_workers < 1:
            raise ValueError('Merserk PNG encode workers must be a positive integer.')
        if isinstance(frame_limit, bool) or not isinstance(frame_limit, int) or frame_limit < 0:
            raise ValueError("Merserk frame limit must be a non-negative integer.")
        input_storage = return_type == "Input"
        if return_type == "Input":
            return_type = "DiskImage" if isinstance(images, DiskImage) else "Tensor"
        if return_type not in {"Tensor", "DiskImage"}:
            raise ValueError("Return type must be Input, Tensor or DiskImage.")
        if return_type == "DiskImage":
            format = str(format).lower()
            if format == "jpeg":
                format = "jpg"
            if format not in vtsImageTypes:
                raise ValueError("Disk format must be jpg, webp or png.")
            if not prefix or prefix in {".", ".."} or any(c in prefix for c in '/\\:'):
                raise ValueError("Disk prefix must be a filename, not a path.")
            if not 1 <= quality <= 101 or not 0 <= compression_level <= 9:
                raise ValueError("Invalid disk quality or compression level.")
            if isinstance(start_sequence, bool) or not isinstance(start_sequence, int) or start_sequence < 0 or isinstance(num_workers, bool) or not isinstance(num_workers, int) or not 0 <= num_workers <= 16:
                raise ValueError("Invalid start sequence or disk worker count.")
        if len(images.shape) != 4 or images.shape[-1] not in (3, 4) or len(images) < 1:
            raise ValueError("Expected a non-empty, equally sized RGB/RGBA image sequence.")
        count, height, width, channels = images.shape
        if not isinstance(enable_frame_interpolation, bool):
            raise ValueError("Enable Frame Interpolation must be a boolean.")
        if enable_frame_interpolation and (isinstance(interpolation_multiplier, bool)
                or not isinstance(interpolation_multiplier, int) or interpolation_multiplier not in (2, 3, 4, 8)):
            raise ValueError("Choose a 2x, 3x, 4x or 8x interpolation multiplier.")
        interpolate = enable_frame_interpolation and count > 1
        multiplier = interpolation_multiplier if interpolate else 1
        output_count = (count - 1) * multiplier + 1
        original_shape = (height, width, channels)
        tw, th = width, height
        if enable_scaling:
            if sizing_mode == "Scale to Min":
                tw, th = self._calculate_target_dimensions(width, height, smallMaxSize, largeMaxSize, divisible_by, scale_type)
            elif sizing_mode == "Multiplier":
                factor = float(upscaling_factor)
                if not np.isfinite(factor) or factor <= 0:
                    raise ValueError("Size multiplier must be positive and finite.")
                tw, th = max(2, int(width * factor / 2 + .5) * 2), max(2, int(height * factor / 2 + .5) * 2)
            else:
                raise ValueError("Unknown sizing mode.")
            if min(tw, th) < 1:
                raise ValueError("Sizing produced a zero dimension. Increase the side sizes or reduce divisible_by.")
            if crop not in {"disabled", "center"}:
                raise ValueError("Crop must be disabled or center.")
        late_downscale = _downscale_after_merserk and enable_scaling and (tw < width or th < height)
        passthrough = not enable_neural_rendering and not interpolate and (tw, th) == (width, height)
        if passthrough:
            if (return_type == "Tensor" and isinstance(images, torch.Tensor)) or (return_type == "DiskImage" and isinstance(images, DiskImage) and images.format == format and input_storage):
                return (images,)
        first = images[0]
        sample = self._center_crop_for_aspect(first.unsqueeze(0), tw, th)[0] if enable_scaling and crop == "center" and not late_downscale else first
        ch, cw = sample.shape[:2]
        upload_size = (width, height) if late_downscale else (min(cw, tw), min(ch, th))
        del sample
        remote = late_downscale or enable_neural_rendering or interpolate or upload_size != (tw, th)
        parameters = dict(nr_passes=nr_passes, nr_style=nr_style, nr_intensity=nr_intensity,
            local_tone_strength=local_tone_strength, local_structure_strength=local_structure_strength,
            skin_structure_strength=skin_structure_strength, automatic_mask=automatic_mask,
            nr_color_strength=nr_color_strength, tone_preservation=tone_preservation,
            face_skin_protection=face_skin_protection, grain_preservation=grain_preservation,
            shimmer_suppression=shimmer_suppression) if enable_neural_rendering else {}
        if _independent_iterations is not None:
            # Still-image iterations have no temporal shimmer parameter.
            parameters.pop("shimmer_suppression", None)
        if remote:
            if max(*upload_size, tw, th) > 16384 or max(upload_size[0] * upload_size[1], tw * th) > 100_000_000:
                raise ValueError("Requested frames exceed the server's size limit.")
            if enable_neural_rendering and not late_downscale and (min(tw, th) < 64 or max(tw, th) > 7680 or min(tw, th) > 4320):
                raise ValueError("Neural output must be at least 64 per side and fit within 7680 by 4320 (either orientation).")
        saved_directory = None
        direct = None
        writer = None
        console_progress = None
        pending = deque()
        success = False
        try:
            if return_type == "DiskImage":
                if _enhanced_output:
                    # Enhanced's ordinary save_images treats its output path literally.
                    if not output_dir:
                        raise FileNotFoundError("Enhanced output directory must not be empty.")
                    destination = Path(output_dir)
                else:
                    destination = Path(os.path.expandvars(output_dir)).expanduser() if output_dir.strip() else Path(folder_paths.get_output_directory()) / "merserk_temporal"
                destination.mkdir(parents=True, exist_ok=True)
                destination = destination.resolve()
                if _direct_disk_write and remote:
                    owned = False
                    try:
                        probe = secrets.token_hex(16)
                        saved_directory = destination / ('vts-direct-' + probe)
                        saved_directory.mkdir()
                        owned = True
                        (saved_directory / '.vts-probe').write_bytes(probe.encode('ascii'))
                        mapped = _windows_path(saved_directory)
                        if not mapped:
                            raise ValueError('No Windows path mapping.')
                        direct = dict(directory=mapped, probe=probe, prefix=prefix,
                                      start_sequence=start_sequence, format=format,
                                      quality=101 if format == "webp" and webp_lossless and not _enhanced_output else quality,
                                      compression_level=compression_level,
                                      tail_indices=list(_direct_tail_indices or []))
                    except (OSError, ValueError, subprocess.SubprocessError):
                        LOG.info('Merserk direct disk output path mapping or staging failed; using streamed output. Check shared-folder access.')
                        if owned:
                            shutil.rmtree(saved_directory)
                        saved_directory = None
                if saved_directory is None:
                    saved_directory = Path(tempfile.mkdtemp(prefix="sequence-", dir=destination))
                if num_workers:
                    writer = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix='vts-temporal-save')
                output = None
            else:
                output = torch.empty((output_count, th, tw, channels), dtype=torch.float32, device="cpu")
            progress = ProgressBar(output_count)
            console_progress = tqdm(total=output_count, unit='frame',
                                    desc='Merserk (waiting for first frame)' if remote else 'Merserk')

            def prepare(index):
                model_management.throw_exception_if_processing_interrupted()
                frame = (first if index == 0 else images[index]).detach().cpu()
                if tuple(frame.shape) != original_shape:
                    raise ValueError("All frames must have identical dimensions and channels.")
                if enable_scaling and crop == "center" and not late_downscale:
                    frame = self._center_crop_for_aspect(frame.unsqueeze(0), tw, th)[0]
                pixels = frame.float().clamp(0, 1).mul(255)
                if not (_enhanced_output and passthrough):
                    pixels = pixels.round()
                pixels = pixels.to(torch.uint8).numpy()
                image = Image.fromarray(pixels)
                if image.size != upload_size:
                    reduced = image.resize(upload_size, Image.Resampling.LANCZOS)
                    image.close()
                    image = reduced
                if _prepared_frame_observer is not None:
                    _prepared_frame_observer(index, image)
                return image

            def save_frame(index, image):
                # Only the final disk copy changes codec; transport stays lossless.
                with image:
                    path = saved_directory / f"{prefix}_{start_sequence + index:06d}.{format}"
                    if format == "jpg":
                        with Image.new("RGB", image.size, "white") as jpeg:
                            if image.mode == "RGBA":
                                with image.getchannel("A") as alpha:
                                    jpeg.paste(image, mask=alpha)
                            else:
                                jpeg.paste(image)
                            if _enhanced_output:
                                jpeg.save(path, format="JPEG", quality=min(quality, 100), optimize=True)
                            else:
                                jpeg.save(path, format="JPEG", quality=min(quality, 100), subsampling=0)
                    elif format == "webp":
                        lossless = (quality == 101) if _enhanced_output else (webp_lossless or quality == 101)
                        if _enhanced_output:
                            image.save(path, format="WEBP", lossless=lossless,
                                       quality=100 if lossless else min(quality, 100), method=min(compression_level, 6))
                        else:
                            image.save(path, format="WEBP", lossless=lossless, exact=lossless,
                                       quality=min(quality, 100), method=min(compression_level, 6))
                    else:
                        image.save(path, format="PNG", compress_level=compression_level,
                                   **({"optimize": compression_level > 0} if _enhanced_output else {}))

            def emit(index, image):
                model_management.throw_exception_if_processing_interrupted()
                if image.size != (tw, th):
                    raise ValueError("Merserk returned incorrect frame dimensions.")
                if _frame_observer is not None:
                    # Tensor bypass previously encoded the original float frames directly.
                    source = (first if index == 0 else images[index]) if _enhanced_output and passthrough else image
                    _frame_observer(index, source)
                if saved_directory is not None:
                    if writer is None:
                        save_frame(index, image.copy())
                    else:
                        if len(pending) >= num_workers:
                            pending.popleft().result()
                        pending.append(writer.submit(save_frame, index, image.copy()))
                else:
                    if (_preserve_originals and interpolate and not enable_neural_rendering
                            and (tw, th) == (width, height) and index % multiplier == 0):
                        output[index].copy_(images[index // multiplier].detach().cpu())
                    else:
                        output[index].copy_(torch.from_numpy(np.array(image, dtype=np.float32) / 255))
                progress.update(1)
                console_progress.update(1)
                if remote and index == 0:
                    console_progress.set_description('Merserk')

            if not remote:
                for index in range(count):
                    with prepare(index) as image:
                        emit(index, image)
            else:
                try:
                    address = urlsplit(server_url.strip().rstrip('/'))
                    if address.scheme not in ('http', 'https', 'ws', 'wss') or not address.netloc or not address.hostname or address.query or address.fragment:
                        raise ValueError('Invalid server URL.')
                    _ = address.port
                except (ValueError, AttributeError) as exc:
                    raise MerserkStartupError('Invalid Merserk server URL.') from exc
                url = urlunsplit(('wss' if address.scheme in ('https','wss') else 'ws', address.netloc,
                    address.path.rstrip('/') + '/vts/enhance_sequence', '', ''))
                setup = dict(version=2 if interpolate else 1, queue_status=True, width=upload_size[0], height=upload_size[1], target_width=tw,
                    target_height=th, channels=channels, frame_count=count, enable_neural_rendering=enable_neural_rendering,
                    vsr_quality={'Low':1,'Medium':2,'High':3,'Ultra':4}[vsr_quality],
                    parameters=parameters, timeout_seconds=timeout_seconds, frame_limit=frame_limit)
                if _independent_iterations is not None:
                    setup["independent_iterations"] = _independent_iterations
                # Omit the default to remain compatible with older servers.
                if upload_chunk_bytes != CHUNK_BYTES:
                    setup['upload_chunk_bytes'] = upload_chunk_bytes
                if raw_upload:
                    setup['input_format'] = 'raw'
                if late_downscale:
                    setup.update(downscale_after_merserk=True, downscale_crop=crop)
                if gpu_stabilization and enable_neural_rendering:
                    setup['gpu_stabilization'] = True
                if interpolate:
                    setup.update(enable_frame_interpolation=True, interpolation_multiplier=multiplier)
                    if gpu_interpolation_motion:
                        setup['gpu_interpolation_motion'] = True
                # Version 3 always carries the v2 interpolation controls.
                setup_started = time.monotonic()
                with _sequence_connection(url, setup, direct, saved_directory, timeout_seconds) as (socket, direct_active), \
                     ThreadPoolExecutor(max_workers=1, thread_name_prefix='vts-temporal-upload') as loader:
                    try:
                        ready = self._ready(socket, timeout_seconds)
                    except MerserkStartupError as exc:
                        if upload_chunk_bytes != CHUNK_BYTES and isinstance(exc.__cause__, MerserkServerError) and str(exc.__cause__.message).startswith('Unknown sequence settings.'):
                            raise ValueError('Merserk rejected the requested upload chunk size; update the server: ' + str(exc)) from exc
                        if raw_upload and isinstance(exc.__cause__, MerserkServerError) and str(exc.__cause__.message).startswith('Unknown sequence settings.'):
                            raise ValueError('Merserk rejected uncompressed upload setup; update the server: ' + str(exc)) from exc
                        raise
                    except TimeoutError as exc:
                        raise MerserkStartupTimeout('Merserk did not become ready before upload.') from exc
                    except (OSError, ConnectionClosed) as exc:
                        raise MerserkStartupError('Merserk did not become ready before upload.') from exc
                    expected = dict(type='ready',version=3 if direct_active else setup['version'],output_count=output_count,
                                    width=tw,height=th,channels=channels,chunk_bytes=CHUNK_BYTES)
                    if (_independent_iterations is not None and
                            (type(ready.get("independent_iterations")) is not int or
                             ready["independent_iterations"] != _independent_iterations)):
                        raise ValueError("Merserk server did not confirm independent iterations; update the server.")
                    if upload_chunk_bytes != CHUNK_BYTES and (type(ready.get('upload_chunk_bytes')) is not int or ready['upload_chunk_bytes'] != upload_chunk_bytes):
                        raise ValueError('Merserk server did not confirm the requested upload chunk size; update the server.')
                    if raw_upload and ready.get('input_format') != 'raw':
                        raise ValueError('Merserk server does not support uncompressed uploads; update the server.')
                    if late_downscale and ready.get('downscale_after_merserk') is not True:
                        raise ValueError('Merserk server does not support downscaling after processing; update the server.')
                    if any(ready.get(k) != v for k,v in expected.items()) or (direct_active and ready.get('direct_output') is not True):
                        raise ValueError("Merserk does not support the expected temporal enhancement protocol.")
                    # Never start uploading unless the server confirms the requested bound.
                    if type(ready.get('frame_limit')) is not int or ready['frame_limit'] != frame_limit:
                        raise ValueError('Merserk server did not confirm the requested frame limit; update the server.')
                    setup_elapsed = time.monotonic() - setup_started
                    # The backend may change after the first processed frame.
                    last_stabilization = None
                    def log_stabilization(message):
                        nonlocal last_stabilization
                        if not (gpu_stabilization and enable_neural_rendering):
                            return
                        backend = message.get('stabilization_backend')
                        if not isinstance(backend, str) or not backend:
                            return
                        reason = message.get('stabilization_fallback_reason')
                        state = (backend, reason)
                        if state != last_stabilization:
                            LOG.info('Merserk stabilization backend: %s%s', backend,
                                     f' (fallback: {reason})' if reason else '')
                            last_stabilization = state
                    last_motion = None
                    def log_motion(message):
                        nonlocal last_motion
                        if not (gpu_interpolation_motion and interpolate):
                            return
                        backend = message.get('interpolation_motion_backend')
                        if not isinstance(backend, str) or not backend:
                            return
                        reason = message.get('interpolation_motion_fallback_reason')
                        state = (backend, reason)
                        if state != last_motion:
                            # OpenCV may silently execute individual operations on CPU.
                            LOG.info('Merserk interpolation motion configured backend: %s%s%s', backend,
                                     f' (fallback: {reason})' if reason else '',
                                     '; OpenCV may fall back internally' if backend == 'opencv_opencl' else '')
                            last_motion = state
                    log_stabilization(ready)
                    log_motion(ready)
                    # Zero delegates backpressure to server queues and the websocket.
                    credits = threading.Semaphore(frame_limit) if frame_limit else None
                    stopped = threading.Event()
                    upload_failure = []

                    def upload():
                        started = time.monotonic()
                        totals = {'credit': 0.0, 'prepare': 0.0, 'png': 0.0, 'next_png_wait': 0.0, 'send': 0.0}
                        maxima = dict.fromkeys(totals, 0.0)
                        credit_count = total_bytes = 0
                        first_frame = 0.0
                        stats_lock = threading.Lock()
                        ready_frames = ready_bytes = peak_ready_frames = peak_ready_bytes = 0
                        pending_frames = deque()
                        payload_kind = 'raw' if raw_upload else 'png'

                        def record(stage, start):
                            elapsed = time.monotonic() - start
                            with stats_lock:
                                totals[stage] += elapsed
                                maxima[stage] = max(maxima[stage], elapsed)

                        def encode(index):
                            nonlocal ready_frames, ready_bytes, peak_ready_frames, peak_ready_bytes
                            stage_start = time.monotonic()
                            image = prepare(index)
                            record('prepare', stage_start)
                            with image:
                                stage_start = time.monotonic()
                                if raw_upload:
                                    frame_bytes = image.tobytes()
                                else:
                                    with io.BytesIO() as buffer:
                                        image.save(buffer, format='PNG', compress_level=1)
                                        frame_bytes = buffer.getvalue()
                                record('png', stage_start)
                            # Account before publishing the future so the peak includes
                            # concurrent completions, but excludes the sender's frame.
                            with stats_lock:
                                ready_frames += 1
                                ready_bytes += len(frame_bytes)
                                peak_ready_frames = max(peak_ready_frames, ready_frames)
                                peak_ready_bytes = max(peak_ready_bytes, ready_bytes)
                            return frame_bytes

                        def check_failures():
                            for future in pending_frames:
                                if future.done() and not future.cancelled():
                                    error = future.exception()
                                    if error is not None:
                                        raise error

                        try:
                            # Raw preparation is bounded independently of the PNG encoder setting.
                            worker_count = 2 if raw_upload else _png_encode_workers
                            with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix='vts-temporal-raw' if raw_upload else 'vts-temporal-png') as encoders:
                                next_index = 0
                                while next_index < min(count, worker_count):
                                    pending_frames.append(encoders.submit(encode, next_index))
                                    next_index += 1
                                try:
                                    for index in range(count):
                                        stage_start = time.monotonic()
                                        while True:
                                            if stopped.is_set(): return
                                            check_failures()
                                            try:
                                                frame_bytes = pending_frames[0].result(timeout=.25)
                                                break
                                            except FutureTimeout:
                                                continue
                                        record('next_png_wait', stage_start)
                                        if credits is not None:
                                            stage_start = time.monotonic()
                                            while not credits.acquire(timeout=.25):
                                                if stopped.is_set(): return
                                                check_failures()
                                            record('credit', stage_start)
                                            credit_count += 1
                                        if stopped.is_set(): return
                                        check_failures()
                                        # A frame waiting for credit still occupies its
                                        # reservation; replace it only when sending.
                                        pending_frames.popleft()
                                        with stats_lock:
                                            ready_frames -= 1
                                            ready_bytes -= len(frame_bytes)
                                        if next_index < count:
                                            pending_frames.append(encoders.submit(encode, next_index))
                                            next_index += 1
                                        stage_start = time.monotonic()
                                        socket.send(json.dumps(dict(type='frame',index=index,bytes=len(frame_bytes))))
                                        for offset in range(0,len(frame_bytes),upload_chunk_bytes):
                                            if stopped.is_set(): return
                                            socket.send(frame_bytes[offset:offset+upload_chunk_bytes])
                                        record('send', stage_start)
                                        total_bytes += len(frame_bytes)
                                        if index == 0:
                                            first_frame = time.monotonic() - started
                                        del frame_bytes
                                finally:
                                    for future in pending_frames:
                                        future.cancel()
                                    pending_frames.clear()
                            if stopped.is_set(): return
                            end_start = time.monotonic()
                            socket.send(json.dumps(dict(type='end')))
                            end_elapsed = time.monotonic() - end_start
                            elapsed = time.monotonic() - started
                            # Worker totals sum concurrent work; send time includes socket backpressure.
                            LOG.info('Merserk upload complete: mode=%s frame_limit=%d frames=%d bytes=%d format=%s upload_chunk_bytes=%d '
                                     'elapsed_s=%.3f MiB_per_s=%.3f setup_ready_s=%.3f first_frame_s=%.3f '
                                     'credit_count=%d credit_total_s=%.3f credit_max_s=%.3f '
                                     'prepare_total_s=%.3f prepare_max_s=%.3f '
                                     '%s_total_s=%.3f %s_max_s=%.3f '
                                     'next_%s_wait_total_s=%.3f next_%s_wait_max_s=%.3f '
                                     'peak_ready_frames=%d peak_ready_bytes=%d '
                                     'send_total_s=%.3f send_max_s=%.3f end_send_s=%.3f '
                                     '(prepare/%s totals are worker-seconds; send time includes socket buffering/backpressure)',
                                     'direct' if direct_active else 'streamed', frame_limit, count, total_bytes, _upload_format, upload_chunk_bytes,
                                     elapsed, total_bytes / (1024 * 1024) / elapsed if elapsed else 0.0,
                                     setup_elapsed, first_frame, credit_count, totals['credit'], maxima['credit'],
                                     totals['prepare'], maxima['prepare'], payload_kind, totals['png'],
                                     payload_kind, maxima['png'],
                                     payload_kind, totals['next_png_wait'],
                                     payload_kind, maxima['next_png_wait'], peak_ready_frames, peak_ready_bytes,
                                     totals['send'], maxima['send'], end_elapsed, payload_kind)
                        except BaseException as exc:
                            # Publish the cause before waking a receiver blocked on the socket.
                            upload_failure.append(exc)
                            socket.close()
                            raise

                    sending = loader.submit(upload)
                    try:
                        index = 0
                        if direct_active:
                            for source_index in range(count):
                                if sending.done() and sending.exception() is not None:
                                    raise sending.exception()
                                frame_done = self._message(socket, time.monotonic() + timeout_seconds)
                                written = 1 if source_index == 0 else 1 + source_index * multiplier
                                log_stabilization(frame_done)
                                log_motion(frame_done)
                                if any(frame_done.get(k) != v for k, v in dict(type='frame_done', index=source_index, written=written).items()):
                                    raise ValueError('Merserk returned an invalid direct frame count or order.')
                                delta = written - index
                                progress.update(delta)
                                console_progress.update(delta)
                                if index == 0:
                                    console_progress.set_description('Merserk')
                                index = written
                                if credits is not None: credits.release()
                        else:
                            for source_index in range(count):
                                for _ in range(1 if source_index == 0 else multiplier):
                                    deadline = time.monotonic() + timeout_seconds
                                    if sending.done() and sending.exception() is not None:
                                        raise sending.exception()
                                    header = self._message(socket, deadline)
                                    log_stabilization(header)
                                    log_motion(header)
                                    if header.get('type') != 'enhanced' or header.get('index') != index:
                                        raise ValueError("Merserk returned frames out of order.")
                                    size = header.get('bytes')
                                    if isinstance(size,bool) or not isinstance(size,int) or not 0 < size <= tw * th * 8 + 1024 * 1024:
                                        raise ValueError("Invalid returned PNG length.")
                                    data = bytearray()
                                    while len(data) < size:
                                        chunk = self._receive(socket,deadline)
                                        if not isinstance(chunk,bytes) or not chunk or len(chunk)>CHUNK_BYTES or len(data)+len(chunk)>size:
                                            raise ValueError("Invalid returned PNG chunk.")
                                        data.extend(chunk)
                                    with Image.open(io.BytesIO(data)) as image:
                                        if image.format != 'PNG' or image.mode != ('RGBA' if channels==4 else 'RGB'):
                                            raise ValueError("Expected an 8-bit PNG with matching channels.")
                                        emit(index,image)
                                    if (saved_directory is None and _preserve_originals and interpolate
                                            and not enable_neural_rendering and (tw, th) == (width, height)
                                            and source_index > 0 and header.get("scene_cut") is True):
                                        # Scene-cut slots repeat the nearest source, including the
                                        # earlier source at the midpoint. Keep original float pixels.
                                        slot = index - (source_index - 1) * multiplier
                                        if 0 < slot < multiplier:
                                            source = source_index - 1 if 2 * slot <= multiplier else source_index
                                            output[index].copy_(images[source].detach().cpu())
                                    del data
                                    index += 1
                                if interpolate:
                                    frame_done = self._message(socket, time.monotonic() + timeout_seconds)
                                    log_stabilization(frame_done)
                                    log_motion(frame_done)
                                    if any(frame_done.get(k) != v for k, v in dict(type='frame_done', index=source_index).items()):
                                        raise ValueError("Merserk returned an invalid interpolation interval.")
                                if credits is not None: credits.release()
                        sending.result()
                        done = self._message(socket,time.monotonic()+timeout_seconds)
                        log_stabilization(done)
                        log_motion(done)
                        if done.get('type') != 'done' or done.get('stats',{}).get('frames') != count:
                            raise ValueError("Merserk did not complete the full sequence.")
                        if (interpolate or direct_active) and done.get('stats', {}).get('output_frames') != output_count:
                            raise ValueError("Merserk did not complete all interpolated frames.")
                        if direct_active:
                            info = dict(count=output_count, width=tw, height=th,
                                        channels=3 if format == 'jpg' else channels)
                            if done.get('direct_output') != info:
                                raise ValueError('Merserk returned invalid direct output metadata.')
                            expected_files = {f"{prefix}_{start_sequence + ordinal:06d}.{format}"
                                              for ordinal in range(output_count)}
                            expected_files.update({'.vts-probe', '.vts-reply'})
                            expected_files.update(f'.vts-context-{ordinal:06d}.png' for ordinal in direct['tail_indices'])
                            entries = {entry.name: entry for entry in os.scandir(saved_directory)}
                            if set(entries) != expected_files or any(
                                    not entry.is_file(follow_symlinks=False) or entry.stat(follow_symlinks=False).st_size == 0
                                    for entry in entries.values()):
                                raise ValueError('Merserk direct output files are incomplete or unexpected.')
                            # Read only bounded samples for image metadata: verifying every
                            # compressed image would reread the entire output sequence.
                            for ordinal in {0, output_count - 1}:
                                path = saved_directory / f"{prefix}_{start_sequence + ordinal:06d}.{format}"
                                with Image.open(path) as image:
                                    if image.format != {'jpg': 'JPEG', 'png': 'PNG', 'webp': 'WEBP'}[format] or image.size != (tw, th) or image.mode != ('RGB' if info['channels'] == 3 else 'RGBA'):
                                        raise ValueError('Invalid direct output image.')
                            for ordinal in direct['tail_indices']:
                                with Image.open(saved_directory / f'.vts-context-{ordinal:06d}.png') as image:
                                    if image.format != 'PNG' or image.size != (tw, th) or image.mode != ('RGBA' if channels == 4 else 'RGB'):
                                        raise ValueError('Invalid direct context image.')
                                    if _frame_observer is not None:
                                        _frame_observer(ordinal, image)
                            for marker in ('.vts-probe', '.vts-reply'):
                                (saved_directory / marker).unlink(missing_ok=True)
                            for ordinal in direct['tail_indices']:
                                (saved_directory / f'.vts-context-{ordinal:06d}.png').unlink()
                    except BaseException:
                        if upload_failure:
                            raise upload_failure[0]
                        raise
                    finally:
                        stopped.set()
                        socket.close()
                        sending.cancel()
            if saved_directory is not None:
                for future in pending:
                    future.result()
                output = DiskImage(prefix=prefix,start_sequence=start_sequence,number_of_images=output_count,
                    output_dir=str(saved_directory),format=format,image=None,
                    compression_level=compression_level,quality=quality)
                output.shape, output.dtype, output.ndim = (output_count,th,tw,3 if format == "jpg" else channels),torch.float32,4
            success = True
            return (output,)
        except MerserkInterpolationUnavailable:
            raise
        except MerserkStartupError as exc:
            if late_downscale:
                raise RuntimeError('Merserk could not perform the requested final downscale: ' + str(exc)) from exc
            raise
        finally:
            if console_progress is not None:
                console_progress.close()
            if writer is not None:
                writer.shutdown(wait=True)
            if saved_directory is not None and not success:
                shutil.rmtree(saved_directory, ignore_errors=True)


NODE_CLASS_MAPPINGS = {"VTS Merserk Temporal Enhance": VTSMerserkTemporalEnhance}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Merserk Temporal Enhance": "VTS Merserk Temporal Enhance"}
