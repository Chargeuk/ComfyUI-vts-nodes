import os
import sys
from pathlib import Path

import torch
import folder_paths

import_dir = os.path.join(os.path.dirname(__file__), "vtsUtils")
if import_dir not in sys.path:
    sys.path.append(import_dir)
from vtsUtils import DiskImage
from vts_image_sizing import ScaleToMinDimensions
from VTS_MerserkTemporalEnhance import VTSMerserkTemporalEnhance
from vts_merserk_adapter import project_merserk_bundle as _project_merserk_bundle, common_merserk_options as _common_merserk_options
from vts_merserk_settings import merserk_input_types


class VTSMerserkEnhance(ScaleToMinDimensions):
    @classmethod
    def INPUT_TYPES(cls):
        strength = {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}
        return {"required": {
            "image": ("IMAGE", {"tooltip": "Image or batch to process, supplied as a normal ComfyUI IMAGE or VTS DiskImage. Each image is enhanced independently; this node does not share temporal history between video frames."}),
            "server_url": ("STRING", {"default": "http://127.0.0.1:7865", "tooltip": "Address of your Windows Merserk server, for example http://127.0.0.1:7865. Required for neural enhancement or enlargement; local downscaling and bypass work without it."}),
            "return_type": (["Tensor", "DiskImage"], {"default": "Tensor", "tooltip": "Tensor returns a normal IMAGE batch held in RAM. DiskImage saves only the final images on this ComfyUI machine and returns their file references, which is more memory-efficient for large batches."}),
            "upscaling_factor": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 16384.0, "step": 0.05, "tooltip": "Used only when scaling is enabled and sizing_mode is Multiplier. Multiplies width and height: 2 doubles each side, 1 keeps the size, and 0.5 halves each side. Dimensions are rounded to even pixels. Enlargement uses RTX VSR; reduction uses Lanczos."}),
            "iterations": ("INT", {"default": 1, "min": 1, "tooltip": "Our outer enhancement loop: feed each result back through neural rendering this many times. Resizing happens once before the loop, and only the final result is returned. 3 iterations with 2 nr_passes means 6 neural evaluations. More iterations take longer and can overprocess detail. Ignored when neural rendering is disabled."}),
            "nr_passes": ("INT", {"default": 1, "min": 1, "max": 4, "tooltip": "Merserk native neural passes within EACH iteration, from 1 to 4. Total neural evaluations = iterations x nr_passes: 2 iterations with 3 passes means 6. Increasing this adds processing and may strengthen changes; it does not resize again. Ignored when neural rendering is disabled."}),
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
            "output_dir": ("STRING", {"default": "", "tooltip": "Used only for DiskImage output. Folder on this ComfyUI machine, not the Merserk server. Blank uses ComfyUI output/merserk. Each run creates its own subfolder containing only the final lossless PNG images."}),
            "timeout_seconds": ("INT", {"default": 600, "min": 1, "tooltip": "Maximum wait for queue readiness or a frame result, including upscaling and neural iterations. On timeout, the sequence is closed and its processing is cancelled."}),
        }, "optional": {
            "enable_scaling": ("BOOLEAN", {"default": True, "tooltip": "Enable resizing using the sizing controls below. Enlargement uses RTX VSR once; reduction uses Lanczos before or after processing according to Downscaling. Off preserves the input dimensions and ignores sizing/crop controls. Neural enhancement can still run."}),
            "enable_neural_rendering": ("BOOLEAN", {"default": True, "tooltip": "Apply Neuroframe enhancement after any resizing. Off skips all neural controls, iterations and NR Passes, but scaling can still run. Turn both this and Enable Scaling off to pass images through, converting storage type only if requested."}),
            "sizing_mode": (["Scale to Min", "Multiplier"], {"default": "Scale to Min", "tooltip": "Scale to Min uses the two side sizes, scale_type and divisible_by rules from VTS Scale To Min. Multiplier uses upscaling_factor to resize both sides proportionally. Used only when Enable Scaling is on."}),
            "smallMaxSize": ("INT", {"default": 512, "min": 0, "max": 16384, "step": 1, "tooltip": "Smaller side target/limit in pixels for Scale to Min mode. Together with largeMaxSize and scale_type it determines output dimensions. The two values are sorted automatically, so entering them backwards is fine. For a 16:9 landscape image, 720 and 1280 typically give 1280 x 720."}),
            "largeMaxSize": ("INT", {"default": 512, "min": 0, "max": 16384, "step": 1, "tooltip": "Larger side target/limit in pixels for Scale to Min mode. The two side values are sorted automatically, so this may be entered smaller than smallMaxSize. Its exact role depends on scale_type; max uses this larger value as the longest output side."}),
            "divisible_by": ("INT", {"default": 2, "min": 0, "max": 512, "step": 1, "tooltip": "Scale to Min only: round each calculated dimension down to a multiple of this number. For example, 1001 becomes 1000 with 8. Use 0 or 1 to disable rounding. Rounding can slightly change aspect ratio; choose sizes large enough that neither side becomes zero."}),
            "crop": (["disabled", "center"], {"default": "disabled", "tooltip": "When scaling, center removes image edges to match the target aspect ratio before resizing. Disabled keeps all content but stretches it if the target aspect ratio differs. For a wide image resized to a square, center cuts off the left/right edges; disabled squeezes the width. No borders are added."}),
            "scale_type": (["small", "large", "max"], {"default": "small", "tooltip": "Scale to Min only. small fits the image within the short/long side limits, largely preserving aspect ratio. large uses both side sizes as the output dimensions, which may change aspect ratio. max sets the longest side to the larger limit and calculates the other proportionally. Divisibility rounding applies afterwards."}),
            "vsr_quality": (["Low", "Medium", "High", "Ultra"], {"default": "Ultra", "tooltip": "RTX VSR quality for enlargement, whether or not neural enhancement follows. Low is lighter; Ultra requests the highest quality and may take longer. This changes upscaling quality, not output dimensions or neural pass counts. Ignored when no enlargement is needed."}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "enhance"
    CATEGORY = "VTS/image"
    DESCRIPTION = "VTS Scale To Min sizing with RTX VSR upscaling followed by optional Neuroframe enhancement. Downscales with Lanczos; repeated enhancement keeps the final dimensions."

    def enhance(self, image, server_url="http://127.0.0.1:7865", return_type="Tensor",
                upscaling_factor=1.0, iterations=1, nr_passes=1, nr_style="Default",
                nr_intensity=1.0, local_tone_strength=1.0, local_structure_strength=1.0,
                skin_structure_strength=-1.0, automatic_mask=False, nr_color_strength=1.0,
                tone_preservation=0.0, face_skin_protection=0.0, grain_preservation=0.0,
                output_dir="", timeout_seconds=600, enable_scaling=True, enable_neural_rendering=True,
                sizing_mode="Multiplier", smallMaxSize=512, largeMaxSize=512, divisible_by=2,
                crop="disabled", scale_type="small", vsr_quality="Ultra", settings=None, **kwargs):
        if return_type not in {"Tensor", "DiskImage"}:
            raise ValueError("Return type must be Tensor or DiskImage.")
        options = dict(kwargs, server_url=server_url, return_type=return_type, upscaling_factor=upscaling_factor,
                       nr_passes=nr_passes, nr_style=nr_style, nr_intensity=nr_intensity,
                       local_tone_strength=local_tone_strength, local_structure_strength=local_structure_strength,
                       skin_structure_strength=skin_structure_strength, automatic_mask=automatic_mask,
                       nr_color_strength=nr_color_strength, tone_preservation=tone_preservation,
                       face_skin_protection=face_skin_protection, grain_preservation=grain_preservation,
                       output_dir=output_dir or str(Path(folder_paths.get_output_directory()) / "merserk"),
                       prefix="image", start_sequence=0, format="png", timeout_seconds=timeout_seconds,
                       enable_scaling=enable_scaling, enable_neural_rendering=enable_neural_rendering,
                       sizing_mode=sizing_mode, smallMaxSize=smallMaxSize, largeMaxSize=largeMaxSize,
                       divisible_by=divisible_by, crop=crop, scale_type=scale_type, vsr_quality=vsr_quality)
        _project_merserk_bundle(options, settings)
        _common_merserk_options(options)
        # Independent images must not acquire temporal stabilization or interpolation.
        if not options["enable_scaling"] and not options["enable_neural_rendering"]:
            if (return_type == "Tensor" and isinstance(image, torch.Tensor)) or (
                    return_type == "DiskImage" and isinstance(image, DiskImage)):
                return (image,)
        options.update(enable_frame_interpolation=False, shimmer_suppression=0,
                       gpu_stabilization=False, gpu_interpolation_motion=False,
                       _independent_iterations=iterations if options["enable_neural_rendering"] else 1)
        if options.get("_direct_disk_write") and return_type == "DiskImage":
            options["_enhanced_output"] = True
        result, _ = VTSMerserkTemporalEnhance().enhance_with_multiplier(image, **options)
        return (result,)


_enhance_inputs = VTSMerserkEnhance.INPUT_TYPES.__func__
@classmethod
def _enhance_inputs_with_common(cls):
    inputs = _enhance_inputs(cls)
    inputs["required"]["server_url"][1]["default"] = "http://127.0.0.1:7865"
    for name, spec in merserk_input_types(prefix="").items():
        if name not in ("server_url", "gpu_stabilization", "gpu_interpolation_motion"):
            inputs["optional"].setdefault(name, spec)
    inputs["optional"]["settings"] = ("VTS_VAE_DECODE_ENHANCED_SETTINGS",)
    return inputs
VTSMerserkEnhance.INPUT_TYPES = _enhance_inputs_with_common


NODE_CLASS_MAPPINGS = {"VTS Merserk Enhance": VTSMerserkEnhance}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Merserk Enhance": "Merserk Neural Enhance VTS"}
