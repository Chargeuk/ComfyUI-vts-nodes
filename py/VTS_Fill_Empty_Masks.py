from bisect import bisect_left


class VTS_Fill_Empty_Masks:
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    FUNCTION = "fill"
    CATEGORY = "VTS"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"mask": ("MASK",)}}

    def fill(self, mask):
        if mask.ndim != 3:
            raise ValueError("mask must have BHW shape")
        if mask.shape[0] == 0:
            return (mask,)

        originals = mask.ne(0).flatten(start_dim=1).any(dim=1).nonzero().flatten().tolist()
        if not originals or len(originals) == mask.shape[0]:
            return (mask,)

        result = mask.clone()
        for index in range(mask.shape[0]):
            pos = bisect_left(originals, index)
            if pos < len(originals) and originals[pos] == index:
                continue
            if pos == 0:
                source = originals[0]
            elif pos == len(originals):
                source = originals[-1]
            else:
                before, after = originals[pos - 1], originals[pos]
                source = before if index - before <= after - index else after
            result[index] = mask[source]
        return (result,)


NODE_CLASS_MAPPINGS = {"VTS Fill Empty Masks": VTS_Fill_Empty_Masks}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Fill Empty Masks": "Fill Empty Masks VTS"}
