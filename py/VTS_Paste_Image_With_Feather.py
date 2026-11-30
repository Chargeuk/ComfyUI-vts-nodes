import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image

import_dir = os.path.join(os.path.dirname(__file__), "vtsUtils")
if import_dir not in sys.path:
    sys.path.append(import_dir)
from vtsUtils import (DiskImage, deep_merge, ensure_image_output_defaults,
                      get_default_image_output_types, resolve_list_mapped_output_identity,
                      save_images)


def _count(images):
    if isinstance(images, torch.Tensor):
        if images.ndim != 4 or any(n <= 0 for n in images.shape) or images.shape[-1] not in (3, 4):
            raise ValueError("images must be non-empty BHWC RGB or RGBA batches")
        return images.shape[0]
    if isinstance(images, DiskImage) and images.number_of_images:
        return images.number_of_images
    raise ValueError("images must be non-empty Tensor or DiskImage batches")


def _frame(images, index):
    frame = images[index] if isinstance(images, torch.Tensor) else images.materialize(start=index, count=1)[0]
    if frame.ndim != 3 or any(n <= 0 for n in frame.shape) or frame.shape[-1] not in (3, 4):
        raise ValueError("images must contain non-empty RGB or RGBA frames")
    return frame


def _path(directory, prefix, sequence, fmt):
    return os.path.normcase(os.path.realpath(os.path.join(directory, f"{prefix}_{sequence:06d}.{fmt}")))


class VTS_Paste_Image_With_Feather:
    DESCRIPTION = "Scale an overlay to a destination dimension and paste it with independent edge feathering."
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "paste"
    CATEGORY = "VTS/image"

    @classmethod
    def INPUT_TYPES(cls):
        return deep_merge(get_default_image_output_types(prefix="paste_image_with_feather"), {"required": {
            "destination": ("IMAGE",), "overlay": ("IMAGE",),
            "match_axis": (["width", "height"], {"default": "width"}),
            "left": ("INT", {"default": 0, "min": -16384, "max": 16384}),
            "top": ("INT", {"default": 0, "min": -16384, "max": 16384}),
            **{f"feather_{edge}": ("INT", {"default": 0, "min": 0, "max": 16384})
               for edge in ("left", "top", "right", "bottom")},
        }})

    def paste(self, destination, overlay, match_axis="width", left=0, top=0,
              feather_left=0, feather_top=0, feather_right=0, feather_bottom=0, **kwargs):
        kwargs.setdefault("prefix", "paste_image_with_feather")
        kwargs = ensure_image_output_defaults(kwargs)
        if match_axis not in ("width", "height"):
            raise ValueError("match_axis must be width or height")
        if min(feather_left, feather_top, feather_right, feather_bottom) < 0:
            raise ValueError("feather values must be non-negative")
        if kwargs["return_type"] not in ("Tensor", "DiskImage"):
            raise ValueError("return_type must be Tensor or DiskImage")
        count, overlay_count = _count(destination), _count(overlay)
        prefix, start = resolve_list_mapped_output_identity(kwargs["prefix"], kwargs["start_sequence"])
        if kwargs["return_type"] == "DiskImage":
            output_paths = {_path(kwargs["output_dir"], prefix, start + i, kwargs["format"]) for i in range(count)}
            for source in (destination, overlay):
                if isinstance(source, DiskImage):
                    if any(_path(source.output_dir, source.prefix, source.start_sequence + i, source.format) in output_paths
                           for i in range(source.number_of_images)):
                        raise ValueError("output overlaps input frames; choose a different destination")
        results = []
        for i in range(count):
            dest, src = _frame(destination, i), _frame(overlay, i % overlay_count)
            dtype = torch.promote_types(dest.dtype, src.dtype)
            if not dtype.is_floating_point:
                dtype = torch.float32
            output_dtype = dtype
            # Half-precision coordinates lose individual pixels at common image sizes.
            work_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
            dest = dest.to(dtype=work_dtype)
            src = src.to(device=dest.device, dtype=work_dtype)
            dh, dw = dest.shape[:2]
            sh, sw = src.shape[:2]
            if match_axis == "width":
                rw, rh = dw, max(1, round(sh * dw / sw))
            else:
                rh, rw = dh, max(1, round(sw * dh / sh))
            result = dest.clone()
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(dw, left + rw), min(dh, top + rh)
            if x0 < x1 and y0 < y1:
                if (rh, rw) != (sh, sw):
                    # Interpolate premultiplied colors so transparent pixels cannot create halos.
                    if src.shape[-1] == 4:
                        src = torch.cat((src[..., :3] * src[..., 3:4], src[..., 3:4]), dim=-1)
                    src = F.interpolate(src.permute(2, 0, 1).unsqueeze(0), size=(rh, rw),
                                        mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
                    if src.shape[-1] == 4:
                        a = src[..., 3:4]
                        src = torch.cat((torch.where(a > 0, src[..., :3] / a.clamp_min(torch.finfo(work_dtype).tiny),
                                                     torch.zeros_like(src[..., :3])), a), dim=-1)
                sx, sy = x0 - left, y0 - top
                patch = src[sy:sy + y1 - y0, sx:sx + x1 - x0]
                # Calculate ramps in the full resized overlay, before clipping to the canvas.
                x = torch.arange(sx, sx + x1 - x0, device=dest.device, dtype=work_dtype)
                y = torch.arange(sy, sy + y1 - y0, device=dest.device, dtype=work_dtype)
                wx, wy = torch.ones_like(x), torch.ones_like(y)
                if feather_left: wx = torch.minimum(wx, x / feather_left)
                if feather_right: wx = torch.minimum(wx, (rw - 1 - x) / feather_right)
                if feather_top: wy = torch.minimum(wy, y / feather_top)
                if feather_bottom: wy = torch.minimum(wy, (rh - 1 - y) / feather_bottom)
                alpha = (wy[:, None] * wx[None, :]).unsqueeze(-1)
                if patch.shape[-1] == 4:
                    alpha = alpha * patch[..., 3:4]
                target = result[y0:y1, x0:x1]
                if target.shape[-1] == 4:
                    da = target[..., 3:4]
                    out_alpha = alpha + da * (1 - alpha)
                    rgb = patch[..., :3] * alpha + target[..., :3] * da * (1 - alpha)
                    target[..., :3] = torch.where(out_alpha > 0, rgb / out_alpha.clamp_min(torch.finfo(work_dtype).tiny), target[..., :3])
                    target[..., 3:4] = out_alpha
                else:
                    target[..., :3] = patch[..., :3] * alpha + target[..., :3] * (1 - alpha)
            if kwargs["return_type"] == "Tensor":
                results.append(result.to(dtype=output_dtype))
            else:
                # Save each frame immediately to keep disk output bounded by one frame.
                save_images(result.unsqueeze(0), prefix=prefix, start_sequence=start + i,
                            output_dir=kwargs["output_dir"], format=kwargs["format"],
                            num_workers=kwargs["num_workers"], compression_level=kwargs["compression_level"],
                            quality=kwargs["quality"])
        if kwargs["return_type"] == "Tensor":
            return (torch.stack(results),)
        disk = DiskImage(prefix, start, count, kwargs["output_dir"], kwargs["format"], None,
                         compression_level=kwargs["compression_level"], quality=kwargs["quality"])
        filename = f"{prefix}_{start:06d}.{kwargs['format']}"
        with Image.open(os.path.join(kwargs["output_dir"], filename)) as saved:
            width, height = saved.size
            channels = 4 if saved.mode == "RGBA" else 3
        disk.shape, disk.ndim, disk.dtype = (count, height, width, channels), 4, torch.float32
        return (disk,)


NODE_CLASS_MAPPINGS = {"VTS Paste Image With Feather": VTS_Paste_Image_With_Feather}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Paste Image With Feather": "Paste Image With Feather VTS"}
