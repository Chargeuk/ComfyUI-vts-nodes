import os
import sys

import torch
import comfy.utils
from PIL import Image

import_dir = os.path.join(os.path.dirname(__file__), "vtsUtils")
if import_dir not in sys.path:
    sys.path.append(import_dir)
from vtsUtils import (DiskImage, deep_merge, ensure_image_output_defaults,
                      get_default_image_output_types, resolve_list_mapped_output_identity,
                      save_images)


class VTS_Stitch_Image_List:
    DESCRIPTION = "Stitch every frame from an image list into one image."
    INPUT_IS_LIST = True
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "stitch"
    CATEGORY = "VTS"

    @classmethod
    def INPUT_TYPES(cls):
        return deep_merge(get_default_image_output_types(prefix="stitch_image_list"), {
            "required": {
                "images": ("IMAGE",),
                "direction": (["right", "down", "left", "up"], {"default": "right"}),
                "layout": (["Scale", "Pad"], {"default": "Scale"}),
                "spacing_width": ("INT", {"default": 0, "min": 0, "max": 1024, "step": 2}),
                "spacing_color": (["white", "black", "red", "green", "blue"], {"default": "white"}),
            }})

    def stitch(self, images, direction="right", layout="Scale", spacing_width=0,
               spacing_color="white", **kwargs):
        # INPUT_IS_LIST wraps widget values too; direct Python calls may use scalars.
        def scalar(value):
            if isinstance(value, (list, tuple)):
                if not value:
                    raise ValueError("widget values cannot be empty")
                return value[0]
            return value

        direction, layout = scalar(direction), scalar(layout)
        spacing_width, spacing_color = scalar(spacing_width), scalar(spacing_color)
        kwargs = {key: scalar(value) for key, value in kwargs.items()}
        kwargs.setdefault("prefix", "stitch_image_list")
        kwargs = ensure_image_output_defaults(kwargs)
        if direction not in ("right", "left", "down", "up") or layout not in ("Scale", "Pad"):
            raise ValueError("invalid direction or layout")
        colors = {"white": (1, 1, 1), "black": (0, 0, 0), "red": (1, 0, 0),
                  "green": (0, 1, 0), "blue": (0, 0, 1)}
        if spacing_color not in colors or spacing_width < 0:
            raise ValueError("invalid spacing color or width")
        if kwargs["return_type"] not in ("Tensor", "DiskImage"):
            raise ValueError("return_type must be Tensor or DiskImage")
        sources = images if isinstance(images, (list, tuple)) else [images]
        if not sources:
            raise ValueError("images list is empty")
        prefix, start = resolve_list_mapped_output_identity(kwargs["prefix"], kwargs["start_sequence"])
        if kwargs["return_type"] == "DiskImage":
            destination = os.path.realpath(os.path.join(kwargs["output_dir"],
                                           f"{prefix}_{start:06d}.{kwargs['format']}"))
            for source in sources:
                if isinstance(source, DiskImage):
                    for index in range(source.number_of_images):
                        path = os.path.realpath(os.path.join(source.output_dir,
                                                f"{source.prefix}_{source.start_sequence + index:06d}.{source.format}"))
                        if os.path.normcase(destination) == os.path.normcase(path):
                            raise ValueError("output overlaps input frames; choose a different destination")

        frames = []
        for source in sources:
            if isinstance(source, DiskImage):
                if not source.number_of_images:
                    raise ValueError("images must contain non-empty batches")
                frames.extend(source[i] for i in range(source.number_of_images))
            elif isinstance(source, torch.Tensor):
                if source.ndim != 4 or any(size <= 0 for size in source.shape):
                    raise ValueError("images must have a non-empty BHWC shape")
                frames.extend(source.unbind(0))
            else:
                raise ValueError("images must contain IMAGE tensors or DiskImages")
        if not frames:
            raise ValueError("images list is empty")
        if any(frame.ndim != 3 or any(size <= 0 for size in frame.shape) or frame.shape[-1] not in (1, 3, 4)
               for frame in frames):
            raise ValueError("images must have non-empty HWC frames with 1, 3, or 4 channels")
        anchor_device = frames[0].device
        output_dtype = frames[0].dtype
        for frame in frames[1:]:
            output_dtype = torch.promote_types(output_dtype, frame.dtype)
        horizontal = direction in ("left", "right")
        anchor_h, anchor_w = frames[0].shape[:2]
        if layout == "Scale":
            scaled = [frames[0]]
            for frame in frames[1:]:
                h, w = frame.shape[:2]
                target_h = anchor_h if horizontal else max(1, round(h * anchor_w / w))
                target_w = max(1, round(w * anchor_h / h)) if horizontal else anchor_w
                if (h, w) != (target_h, target_w):
                    frame = comfy.utils.common_upscale(frame.unsqueeze(0).movedim(-1, 1),
                                                       target_w, target_h, "lanczos", "disabled").movedim(1, -1)[0]
                scaled.append(frame)
            frames = scaled
        if direction in ("left", "up"):
            frames.reverse()
        channels = max(frame.shape[-1] for frame in frames)
        cross = max(frame.shape[0 if horizontal else 1] for frame in frames)
        gap = spacing_width + spacing_width % 2
        length = sum(frame.shape[1 if horizontal else 0] for frame in frames) + gap * (len(frames) - 1)
        shape = (1, cross, length, channels) if horizontal else (1, length, cross, channels)
        pad = 1.0 if spacing_color == "white" else 0.0
        result = torch.full(shape, pad, dtype=output_dtype, device=anchor_device)
        offset = 0
        for index, frame in enumerate(frames):
            frame = frame.to(device=result.device, dtype=result.dtype)
            h, w, c = frame.shape
            cross_offset = (cross - (h if horizontal else w)) // 2
            region = (result[0, cross_offset:cross_offset + h, offset:offset + w]
                      if horizontal else result[0, offset:offset + h, cross_offset:cross_offset + w])
            if c == 1 and channels >= 3:
                region[..., :3] = frame.expand(-1, -1, 3)
                if channels == 4:
                    region[..., 3] = 1
            else:
                region[..., :c] = frame
                if c < channels:
                    region[..., c:] = 1
            offset += w if horizontal else h
            if index < len(frames) - 1 and gap:
                gap_region = (result[0, :, offset:offset + gap] if horizontal
                              else result[0, offset:offset + gap, :])
                gap_region.zero_()
                for channel, value in enumerate(colors[spacing_color][:min(3, channels)]):
                    gap_region[..., channel] = value
                if channels == 4:
                    gap_region[..., 3] = 1
                offset += gap
        if kwargs["return_type"] == "Tensor":
            return (result,)
        save_images(result, prefix=prefix, start_sequence=start, output_dir=kwargs["output_dir"],
                    format=kwargs["format"], num_workers=kwargs["num_workers"],
                    compression_level=kwargs["compression_level"], quality=kwargs["quality"])
        disk = DiskImage(prefix, start, 1, kwargs["output_dir"], kwargs["format"], None,
                         compression_level=kwargs["compression_level"], quality=kwargs["quality"])
        with Image.open(os.path.join(kwargs["output_dir"], f"{prefix}_{start:06d}.{kwargs['format']}")) as saved:
            width, height = saved.size
            channels = 4 if saved.mode == "RGBA" else 3
        disk.shape = (1, height, width, channels)
        disk.ndim, disk.dtype = 4, torch.float32
        return (disk,)


NODE_CLASS_MAPPINGS = {"VTS Stitch Image List": VTS_Stitch_Image_List}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Stitch Image List": "Stitch Image List VTS"}
