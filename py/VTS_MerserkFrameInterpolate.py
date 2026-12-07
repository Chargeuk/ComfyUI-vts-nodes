import os
import sys
from pathlib import Path

import folder_paths

import_dir = os.path.join(os.path.dirname(__file__), "vtsUtils")
if import_dir not in sys.path:
    sys.path.append(import_dir)
from vtsUtils import DiskImage
from VTS_MerserkTemporalEnhance import VTSMerserkTemporalEnhance
from vts_merserk_adapter import project_merserk_bundle as _project_merserk_bundle, common_merserk_options as _common_merserk_options
from vts_merserk_settings import merserk_input_types


class VTSMerserkFrameInterpolate:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Ordered IMAGE batch or VTS DiskImage sequence. All frames must have the same dimensions and RGB/RGBA channels. At least two frames are needed to interpolate; a single frame is passed through or converted to the requested storage type."}),
            "server_url": ("STRING", {"default": "http://127.0.0.1:7865", "tooltip": "Address of the Windows Merserk server with the VTS interpolation streaming API, for example http://127.0.0.1:7865. Upload lossless PNG or uncompressed frames; streamed results use PNG. A shared drive is only needed for direct disk output."}),
            "multiplier": ([2, 3, 4, 8], {"default": 2, "tooltip": "2x adds 1 frame between originals; 4x adds 3; 8x adds 7. 3x adds 2 at 37.5% and 62.5%, not exact thirds, and costs roughly as much as 8x. Output count = (input count - 1) x multiplier + 1. Set the downstream video FPS to source FPS x multiplier to keep the same duration. Higher cascades can accumulate artifacts."}),
            "return_type": (["Input", "Tensor", "DiskImage"], {"default": "Input", "tooltip": "Input keeps the input storage type. Tensor allocates the complete output IMAGE batch in RAM. DiskImage writes final frames incrementally on this ComfyUI machine and is more memory-efficient for long clips. Streamed results include source and generated frames; Tensor output retains original source values."}),
        }, "optional": {
            "output_dir": ("STRING", {"default": "", "tooltip": "DiskImage only: output folder on this ComfyUI machine, not Merserk. Blank uses ComfyUI output/merserk_interpolate. Each run creates a separate subfolder. Ignored for Tensor output."}),
            "prefix": ("STRING", {"default": "interpolated", "tooltip": "DiskImage only: filename prefix, not a folder. For example, prefix=interpolated and start_sequence=0 produces interpolated_000000.png, interpolated_000001.png, and so on. Ignored for Tensor output."}),
            "start_sequence": ("INT", {"default": 0, "min": 0, "tooltip": "DiskImage only: number used for the first saved filename. 100 starts at interpolated_000100.png with the default prefix. Changes filenames only; it does not skip input frames or change timing."}),
            "format": (["png", "webp"], {"default": "png", "tooltip": "DiskImage only: PNG or lossless WebP for saved frames. Both preserve the encoded 8-bit pixels; neither preserves arbitrary float/HDR values. WebP file size and encoding time differ from PNG. This does not change the upload format; streamed results use PNG."}),
            "compression_level": ("INT", {"default": 1, "min": 0, "max": 9, "tooltip": "DiskImage PNG only: 0 uses no compression and 9 requests the most compression. Higher levels generally make smaller files but take longer; pixel quality is identical at every level. Ignored for WebP and Tensor output. PNG uploads use level 1."}),
            "timeout_seconds": ("INT", {"default": 600, "min": 1, "tooltip": "Maximum wait for a server response or one input frame's results. Queue status messages keep the readiness wait alive while other jobs finish; the limit still applies during rendering. Increase for large frames or 3x/8x interpolation. A timeout closes the stream and cancels its processing. Connection establishment is capped at 30 seconds."}),
        }}

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "actual_interpolation_multiplier")
    FUNCTION = "interpolate"
    CATEGORY = "VTS/video"
    DESCRIPTION = "Stream a sequence to Windows Merserk for interpolation. Tensor output retains original frame values, including repeated frames at scene cuts."

    def interpolate(self, images, server_url="http://127.0.0.1:7865", multiplier=2,
                    return_type="Input", output_dir="", prefix="interpolated", start_sequence=0,
                    format="png", compression_level=1, timeout_seconds=600, settings=None, **kwargs):
        if multiplier not in (2, 3, 4, 8):
            raise ValueError("Multiplier must be 2, 3, 4 or 8.")
        options = dict(kwargs, server_url=server_url, return_type=return_type,
                       output_dir=output_dir, prefix=prefix, start_sequence=start_sequence,
                       format=format, compression_level=compression_level, timeout_seconds=timeout_seconds,
                       enable_frame_interpolation=True, interpolation_multiplier=multiplier,
                       enable_neural_rendering=False)
        options.setdefault("enable_scaling", False)
        _project_merserk_bundle(options, settings)
        # This node has no temporal enhancement, even when sharing Enhanced settings.
        options["enable_neural_rendering"] = False
        options["gpu_stabilization"] = False
        _common_merserk_options(options)
        options.update(_preserve_originals=True, gpu_stabilization=False, shimmer_suppression=0)
        direct = options.get("_direct_disk_write", False)
        disk = return_type == "DiskImage" or (return_type == "Input" and isinstance(images, DiskImage))
        if direct and disk:
            options["_enhanced_output"] = True
            options["output_dir"] = output_dir or str(Path(folder_paths.get_output_directory()) / "merserk_interpolate")
            options["quality"] = 101
        elif not output_dir:
            options["output_dir"] = str(Path(folder_paths.get_output_directory()) / "merserk_interpolate")
        return VTSMerserkTemporalEnhance().enhance_with_multiplier(images, **options)


# Append new controls so saved workflow widget positions remain unchanged.
_interpolate_inputs = VTSMerserkFrameInterpolate.INPUT_TYPES.__func__
@classmethod
def _interpolate_inputs_with_common(cls):
    inputs = _interpolate_inputs(cls)
    inputs["required"]["server_url"][1]["default"] = "http://127.0.0.1:7865"
    for name, spec in merserk_input_types(prefix="").items():
        if name not in ("server_url", "gpu_stabilization"):
            inputs["optional"].setdefault(name, spec)
    temporal = VTSMerserkTemporalEnhance.INPUT_TYPES()
    controls = {**temporal["required"], **temporal.get("optional", {})}
    for name in ("sizing_mode", "upscaling_factor", "smallMaxSize", "largeMaxSize",
                 "divisible_by", "crop", "scale_type", "vsr_quality"):
        inputs["optional"].setdefault(name, controls[name])
    inputs["optional"]["enable_scaling"] = ("BOOLEAN", {"default": False})
    inputs["optional"]["settings"] = ("VTS_VAE_DECODE_ENHANCED_SETTINGS",)
    return inputs
VTSMerserkFrameInterpolate.INPUT_TYPES = _interpolate_inputs_with_common


NODE_CLASS_MAPPINGS = {"VTS Merserk Frame Interpolate": VTSMerserkFrameInterpolate}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Merserk Frame Interpolate": "VTS Merserk Frame Interpolate"}
