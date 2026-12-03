"""Register the resize operation used in the FoxBaze try-on graph."""

from .image_nodes import ImageResizeKJv2

NODE_CLASS_MAPPINGS = {"ImageResizeKJv2": ImageResizeKJv2}
