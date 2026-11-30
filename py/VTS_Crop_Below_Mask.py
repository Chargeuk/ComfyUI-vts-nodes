import os
import sys
import torch
from PIL import Image

import_dir = os.path.join(os.path.dirname(__file__), "vtsUtils")
if import_dir not in sys.path:
    sys.path.append(import_dir)
from vtsUtils import (DiskImage, deep_merge, ensure_image_defaults,
                      get_default_image_input_types, resolve_list_mapped_output_identity,
                      save_images)


class VTS_Crop_Below_Mask:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "crop"
    CATEGORY = "VTS"

    @classmethod
    def INPUT_TYPES(cls):
        types = deep_merge(get_default_image_input_types(prefix="crop_below_mask"),
                           {"required": {"mask": ("MASK",)}})
        types["required"].pop("edit_in_place")
        return types

    def crop(self, image, mask, **kwargs):
        if not isinstance(image, (torch.Tensor, DiskImage)):
            raise ValueError("image must be an IMAGE tensor or DiskImage")
        shape = image.shape
        if shape is None or len(shape) != 4 or any(d <= 0 for d in shape):
            raise ValueError("image must have a non-empty BHWC shape")
        if not isinstance(mask, torch.Tensor):
            raise ValueError("mask must be a MASK tensor")
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        if mask.ndim != 3:
            raise ValueError("mask must have HW or BHW shape")
        if tuple(mask.shape[1:]) != tuple(shape[1:3]):
            raise ValueError("mask spatial dimensions must match the image height and width")
        if mask.shape[0] not in (1, shape[0]):
            raise ValueError("mask batch size must be one or match the image batch size")
        rows = (mask > 0).any(dim=(0, 2)).nonzero().flatten()
        first_row = int(rows[-1].item()) + 1 if rows.numel() else 0
        if first_row >= shape[1]:
            raise ValueError("mask reaches the bottom row; no image rows remain below it")

        # Preserve the configured destination instead of copying the input's
        # identity, which would overwrite the source.
        return_type = kwargs.get("return_type", "Input")
        kwargs.setdefault("prefix", "crop_below_mask")
        kwargs = ensure_image_defaults({"image": image, **kwargs, "return_type": "Tensor"})
        if return_type == "Input":
            return_type = "Tensor" if isinstance(image, torch.Tensor) else "DiskImage"
        elif return_type == "Input or DiskImage":
            return_type = "DiskImage"
        prefix, start = resolve_list_mapped_output_identity(kwargs["prefix"], kwargs["start_sequence"])
        output_dir, image_format = kwargs["output_dir"], kwargs["format"]
        if isinstance(image, DiskImage) and return_type == "DiskImage":
            same_files = (os.path.realpath(output_dir) == os.path.realpath(image.output_dir)
                          and prefix == image.prefix and image_format == image.format)
            overlaps = start < image.start_sequence + shape[0] and image.start_sequence < start + shape[0]
            if same_files and overlaps:
                raise ValueError("output overlaps input frames; choose a different destination")

        batches = []
        for offset in range(0, shape[0], kwargs["batch_size"]):
            count = min(kwargs["batch_size"], shape[0] - offset)
            batch = (image[offset:offset + count] if isinstance(image, torch.Tensor)
                     else image.load_images(start_sequence=image.start_sequence + offset, count=count))
            if len(batch) != count:
                raise ValueError(f"DiskImage returned {len(batch)} frames; expected {count}")
            cropped = batch[:, first_row:, :, :]
            if return_type == "Tensor":
                batches.append(cropped)
            elif return_type == "DiskImage":
                save_images(cropped, prefix=prefix, start_sequence=start + offset,
                            output_dir=output_dir, format=image_format,
                            num_workers=kwargs["num_workers"],
                            compression_level=kwargs["compression_level"], quality=kwargs["quality"])
            else:
                raise ValueError(f"unsupported return_type: {return_type}")
        if return_type == "Tensor":
            return (torch.cat(batches, dim=0),)
        result = DiskImage(prefix=prefix, start_sequence=start, number_of_images=shape[0],
                           output_dir=output_dir, format=image_format, image=None,
                           compression_level=kwargs["compression_level"], quality=kwargs["quality"])
        first_path = os.path.join(output_dir, f"{prefix}_{start:06d}.{image_format}")
        with Image.open(first_path) as saved:
            width, height = saved.size
            channels = 4 if saved.mode == "RGBA" else 3
        result.shape = (shape[0], height, width, channels)
        result.ndim = 4
        result.dtype = torch.float32
        return (result,)


NODE_CLASS_MAPPINGS = {"VTS Crop Below Mask": VTS_Crop_Below_Mask}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Crop Below Mask": "Crop Below Mask VTS"}

