import re

import torch


_INDEX_TOKEN = re.compile(r"(-?[0-9]+)(?:\s*-\s*(-?[0-9]+))?\Z")


def _parse_indexes(indexes, size):
    ranges = []
    for raw_token in indexes.split(","):
        token = raw_token.strip()
        match = _INDEX_TOKEN.fullmatch(token)
        if not match:
            raise ValueError(f"Invalid index token: {token!r}")
        try:
            endpoints = [int(value) for value in match.groups() if value is not None]
        except ValueError as exc:
            raise ValueError(f"Invalid index token: {token!r}") from exc
        resolved = [value + size if value < 0 else value for value in endpoints]
        if any(value < 0 or value >= size for value in resolved):
            raise ValueError(f"Index token out of range: {token!r}")
        if len(resolved) == 1:
            resolved.append(resolved[0])
        ranges.append((min(resolved), max(resolved)))
    return ranges


class VTS_Clear_Mask_Batch_Indexes:
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "clear"
    CATEGORY = "VTS"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK",),
            "indexes": ("STRING", {"default": "", "multiline": True}),
        }}

    def clear(self, mask, indexes):
        if mask.ndim != 3:
            raise ValueError("mask must have BHW shape")
        if not indexes.strip():
            return (mask,)

        ranges = _parse_indexes(indexes, mask.shape[0])
        result = mask.clone()
        for start, end in ranges:
            result[start:end + 1] = 0
        return (result,)


class VTS_Clear_Mask_List_Indexes:
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (True,)
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "clear"
    CATEGORY = "VTS"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK",),
            "indexes": ("STRING", {"default": "", "multiline": True}),
        }}

    def clear(self, mask, indexes):
        indexes = indexes[0]
        if not indexes.strip():
            return (mask,)

        ranges = _parse_indexes(indexes, len(mask))
        result = list(mask)
        for start, end in ranges:
            for index in range(start, end + 1):
                result[index] = torch.zeros_like(mask[index])
        return (result,)


NODE_CLASS_MAPPINGS = {
    "VTS Clear Mask Batch Indexes": VTS_Clear_Mask_Batch_Indexes,
    "VTS Clear Mask List Indexes": VTS_Clear_Mask_List_Indexes,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VTS Clear Mask Batch Indexes": "Clear Mask Batch Indexes VTS",
    "VTS Clear Mask List Indexes": "Clear Mask List Indexes VTS",
}
