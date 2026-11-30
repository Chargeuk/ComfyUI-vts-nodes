import numpy as np
import torch
from scipy import ndimage


class VTS_Keep_Largest_Mask_Island:
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "keep_largest"
    CATEGORY = "VTS"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK",),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    def keep_largest(self, mask, threshold=0.5):
        if mask.ndim != 3:
            raise ValueError("mask must have BHW shape")

        result = torch.zeros_like(mask)
        # Only thresholded boolean masks travel to the CPU; copy original
        # selected pixels on their original device and dtype.
        foreground = mask.gt(threshold).detach().cpu().numpy()
        for index, frame in enumerate(foreground):
            labels, count = ndimage.label(frame, structure=np.ones((3, 3), dtype=np.uint8))
            if count == 0:
                continue
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            # Labels are assigned in reading order; argmax selects the first tie.
            largest = sizes.argmax()
            selected = torch.from_numpy(labels == largest).to(device=mask.device)
            result[index] = torch.where(selected, mask[index], result[index])
        return (result,)


NODE_CLASS_MAPPINGS = {"VTS Keep Largest Mask Island": VTS_Keep_Largest_Mask_Island}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Keep Largest Mask Island": "Keep Largest Mask Island VTS"}
