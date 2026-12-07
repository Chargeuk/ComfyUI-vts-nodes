"""Shared Merserk transport controls and temporal-node mapping."""

def merserk_input_types(prefix="merserk_"):
    controls = {
        "server_url": ("STRING", {"default": "http://127.0.0.1:7865", "tooltip": "Merserk service address."}),
        "direct_disk_write": ("BOOLEAN", {"default": False, "tooltip": "Write final DiskImage files to a verified shared folder."}),
        "frame_limit": ("INT", {"default": 10, "min": 0, "tooltip": "Maximum source frames in flight; 0 uses connection backpressure."}),
        "gpu_stabilization": ("BOOLEAN", {"default": False, "tooltip": "Use GPU temporal stabilization when supported."}),
        "gpu_interpolation_motion": ("BOOLEAN", {"default": False, "tooltip": "Request OpenCL interpolation motion estimation when supported."}),
        "downscaling": (["Downscale Before Send", "Downscale After Merserk"], {"default": "Downscale Before Send", "display_name": "Downscaling", "tooltip": "Resize before upload or after Merserk processing."}),
        "png_encode_workers": ("INT", {"default": 2, "min": 1, "step": 1, "tooltip": "Concurrent PNG upload encoders."}),
        "upload_format": (["PNG", "Uncompressed"], {"default": "PNG", "tooltip": "Upload lossless PNG or uncompressed RGB/RGBA."}),
        "upload_chunk_mib": ("FLOAT", {"default": 0.25, "min": 0.001, "max": 16.0, "step": 0.001, "tooltip": "Maximum upload chunk size in MiB."}),
    }
    return {prefix + key: value for key, value in controls.items()}


def merserk_settings(values, prefix="merserk_"):
    """Extract transport settings, filling defaults for absent fields."""
    return {key[len(prefix):]: values.get(key, spec[1]["default"])
            for key, spec in merserk_input_types(prefix).items()}


def temporal_options(settings):
    """Convert unprefixed settings to temporal transport arguments."""
    downscaling = settings["downscaling"]
    if downscaling not in ("Downscale Before Send", "Downscale After Merserk"):
        raise ValueError("Unknown Merserk downscaling mode.")
    return {
        "server_url": settings["server_url"],
        "_direct_disk_write": settings["direct_disk_write"],
        "frame_limit": settings["frame_limit"],
        "gpu_stabilization": settings["gpu_stabilization"],
        "gpu_interpolation_motion": settings["gpu_interpolation_motion"],
        "_downscale_after_merserk": downscaling == "Downscale After Merserk",
        "_png_encode_workers": settings["png_encode_workers"],
        "_upload_format": settings["upload_format"],
        "_upload_chunk_mib": settings["upload_chunk_mib"],
    }
