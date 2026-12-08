from .nodes.image_nodes import ImageResizeKJv2
from .nodes.nodes import INTConstant, SimpleCalculatorKJ

NODE_CLASS_MAPPINGS = {
    "ImageResizeKJv2": ImageResizeKJv2,
    "INTConstant": INTConstant,
    "SimpleCalculatorKJ": SimpleCalculatorKJ,
}
