import re


_INDEX_TOKEN = re.compile(r"(-?[0-9]+)(?:\s*-\s*(-?[0-9]+))?\Z")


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

        batch_size = mask.shape[0]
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
            resolved = [value + batch_size if value < 0 else value for value in endpoints]
            if any(value < 0 or value >= batch_size for value in resolved):
                raise ValueError(f"Index token out of range: {token!r}")
            if len(resolved) == 1:
                resolved.append(resolved[0])
            ranges.append((min(resolved), max(resolved)))

        result = mask.clone()
        for start, end in ranges:
            result[start:end + 1] = 0
        return (result,)


NODE_CLASS_MAPPINGS = {"VTS Clear Mask Batch Indexes": VTS_Clear_Mask_Batch_Indexes}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VTS Clear Mask Batch Indexes": "Clear Mask Batch Indexes VTS"
}
