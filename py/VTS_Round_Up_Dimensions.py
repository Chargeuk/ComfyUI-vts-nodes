"""Round image dimensions up independently to a requested multiple."""

from comfy_api.latest import io


class VTS_Round_Up_Dimensions(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VTS Round Up Dimensions",
            display_name="Round Up Dimensions VTS",
            category="VTS",
            description="Round width and height independently up to the next multiple.",
            inputs=[
                io.Int.Input("width", default=1920, min=1, step=1,
                             tooltip="Positive input width in pixels."),
                io.Int.Input("height", default=1080, min=1, step=1,
                             tooltip="Positive input height in pixels."),
                io.Int.Input("multiple", default=64, min=1, step=1,
                             tooltip="Positive integer that both output dimensions must be divisible by."),
            ],
            outputs=[
                io.Int.Output("width", tooltip="Input width rounded up to a multiple."),
                io.Int.Output("height", tooltip="Input height rounded up to a multiple."),
                io.Int.Output("delta_x", tooltip="Pixels added to the input width."),
                io.Int.Output("delta_y", tooltip="Pixels added to the input height."),
            ],
        )

    @classmethod
    def execute(cls, width, height, multiple):
        for name, value in (("width", width), ("height", height), ("multiple", multiple)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        rounded_width = (width + multiple - 1) // multiple * multiple
        rounded_height = (height + multiple - 1) // multiple * multiple
        return io.NodeOutput(rounded_width, rounded_height, rounded_width - width, rounded_height - height)


NODE_CLASS_MAPPINGS = {"VTS Round Up Dimensions": VTS_Round_Up_Dimensions}
NODE_DISPLAY_NAME_MAPPINGS = {"VTS Round Up Dimensions": "Round Up Dimensions VTS"}
