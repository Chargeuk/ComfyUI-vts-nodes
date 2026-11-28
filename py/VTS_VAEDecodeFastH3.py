import os
import sys

import folder_paths
from comfy import model_management

_utils = os.path.join(os.path.dirname(__file__), "vtsUtils")
if _utils not in sys.path:
    sys.path.append(_utils)

from vts_latent_nodes import disk_latent_node
from vtsUtils import (DiskImage, deep_merge, ensure_image_output_defaults,
                      get_default_image_output_types,
                      resolve_list_mapped_output_identity, save_images)


def _decoder_class():
    # Resolve at execution time so VTS can load without the optional package.
    import nodes
    decoder = nodes.NODE_CLASS_MAPPINGS.get("OpenH3RegenFastVAEDecode")
    if decoder is None:
        raise RuntimeError("VAE Decode VTS (Fast H3) requires the installed and enabled "
                           "ComfyUI-Open-H3-Regenerate Fast VAE Decode node.")
    return decoder


@disk_latent_node(inputs=('samples',), outputs=(), prefix='VAE Decode VTS (Fast H3)')
class VTS_VAEDecodeFastH3:
    @classmethod
    def INPUT_TYPES(cls):
        # Keep the node discoverable when the optional decoder is not installed.
        # When present, its schema remains the source of truth for its inputs.
        import nodes
        decoder = nodes.NODE_CLASS_MAPPINGS.get("OpenH3RegenFastVAEDecode")
        if decoder is not None:
            inputs = decoder.INPUT_TYPES()
        else:
            vaes = folder_paths.get_filename_list("vae")
            default = next((name for name in vaes if "fast_h3_vae_noncausal" in name.lower()),
                           vaes[0] if vaes else "")
            inputs = {"required": {"samples": ("LATENT",),
                                   "vae_name": (vaes, {"default": default}),
                                   "keep_loaded": ("BOOLEAN", {"default": False})},
                      "optional": {"vae": ("VAE",)}}
        return deep_merge(inputs, get_default_image_output_types(prefix="vae_decode"))

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "VTS/latent"
    DESCRIPTION = "Open-H3-Regenerate Fast H3 VAE decode with Tensor or DiskLatent input and Tensor or DiskImage output."

    def decode(self, samples, vae_name, keep_loaded, vae=None, **kwargs):
        options = ensure_image_output_defaults(kwargs)
        images, = _decoder_class()().decode(samples, vae_name, keep_loaded, vae=vae)
        if options["return_type"] == "Tensor":
            return (images,)

        prefix, start = resolve_list_mapped_output_identity(options["prefix"], options["start_sequence"])
        paths = save_images(image=images, prefix=prefix, start_sequence=start,
                            output_dir=options["output_dir"], format=options["format"],
                            num_workers=options["num_workers"], compression_level=options["compression_level"],
                            quality=options["quality"])
        result = DiskImage(prefix=prefix, start_sequence=start, number_of_images=len(paths),
                           output_dir=options["output_dir"], format=options["format"], image=images,
                           compression_level=options["compression_level"], quality=options["quality"])
        del images
        model_management.soft_empty_cache()
        return (result,)


NODE_CLASS_MAPPINGS = {"VTS VAE Decode Fast H3": VTS_VAEDecodeFastH3}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS VAE Decode Fast H3": "VAE Decode VTS (Fast H3)"}
