"""Project Enhanced settings onto Merserk adapters without decoder dependencies."""
from vts_merserk_settings import merserk_input_types, merserk_settings, temporal_options


# Only Merserk processing controls travel with an Enhanced settings bundle.
_PROCESSING = {
    "server_url", "direct_disk_write", "frame_limit", "gpu_stabilization", "gpu_interpolation_motion",
    "downscaling", "png_encode_workers", "upload_format", "upload_chunk_mib",
    "upscaling_factor", "nr_passes", "nr_style", "nr_intensity", "local_tone_strength",
    "local_structure_strength", "skin_structure_strength", "automatic_mask", "nr_color_strength",
    "tone_preservation", "face_skin_protection", "grain_preservation", "shimmer_suppression",
    "timeout_seconds", "sizing_mode", "smallMaxSize", "largeMaxSize", "divisible_by", "crop",
    "scale_type", "vsr_quality", "interpolation_multiplier",
}


def project_merserk_bundle(options, bundle):
    if bundle is None:
        return options
    if not isinstance(bundle, dict):
        raise ValueError("Invalid Enhanced settings bundle.")
    for key, value in bundle.items():
        if key.startswith("merserk_") and key[8:] in _PROCESSING:
            options[key[8:]] = value
    if "merserk_sizing_mode" in bundle:
        options["enable_scaling"] = options.get("sizing_mode") != "None"
        if not options["enable_scaling"]:
            options["sizing_mode"] = "Scale to Min"
    if "merserk_nr_style" in bundle:
        options["enable_neural_rendering"] = options.get("nr_style") != "None"
        if not options["enable_neural_rendering"]:
            options["nr_style"] = "Default"
    if "merserk_interpolation_multiplier" in bundle:
        multiplier = bundle["merserk_interpolation_multiplier"]
        if type(multiplier) is not int or multiplier not in (1, 2, 3, 4, 8):
            raise ValueError("Invalid Merserk interpolation multiplier.")
        options["enable_frame_interpolation"] = multiplier > 1
        options["interpolation_multiplier"] = max(2, multiplier)
    return options


def common_merserk_options(options):
    common = merserk_settings({"merserk_" + key: value for key, value in options.items()})
    for name in merserk_input_types():
        options.pop(name[8:], None)
    options.update(temporal_options(common))
    return options
