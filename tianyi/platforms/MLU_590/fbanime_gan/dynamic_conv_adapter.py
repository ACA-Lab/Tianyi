"""Registry adapter: constant Conv weights stay native; dynamic weights stay runtime args."""

from onnx import defs
from onnx2torch.node_converters import registry
from onnx2torch.utils.common import OnnxMapping, OperationConverterResult

from .dynamic_conv import from_onnx_metadata

ALLOWED = {
    "Conv": {"auto_pad", "dilations", "group", "kernel_shape", "pads", "strides"},
    "ConvTranspose": {
        "auto_pad",
        "dilations",
        "group",
        "kernel_shape",
        "output_padding",
        "output_shape",
        "pads",
        "strides",
    },
}


def _validate_dynamic_attributes(op_type, node):
    attributes = dict(node.attributes)
    unknown = set(attributes) - ALLOWED[op_type]
    if unknown:
        raise NotImplementedError(
            f"{node.unique_name}: unsupported attributes {sorted(unknown)}"
        )
    if attributes.get("auto_pad", "NOTSET") != "NOTSET":
        raise NotImplementedError(f"{node.unique_name}: auto_pad is not implemented")
    pads = attributes.get("pads", [0, 0, 0, 0])
    if len(pads) != 4 or pads[:2] != pads[2:]:
        raise NotImplementedError(
            f"{node.unique_name}: asymmetric pads are not implemented"
        )
    if op_type == "ConvTranspose":
        output_padding = attributes.get("output_padding", [0, 0])
        if output_padding != [0, 0] or "output_shape" in attributes:
            raise NotImplementedError(
                f"{node.unique_name}: output_padding/output_shape variant is not implemented"
            )
    return attributes


def make_wrapper(op_type, original_converter):
    def converter(node, graph):
        weight_name = node.input_values[1]
        if weight_name in graph.initializers:
            return original_converter(node, graph)
        attributes = _validate_dynamic_attributes(op_type, node)
        module = from_onnx_metadata(op_type, attributes)
        inputs = list(node.input_values[:2])
        if len(node.input_values) > 2 and node.input_values[2]:
            inputs.append(node.input_values[2])
        return OperationConverterResult(
            torch_module=module,
            onnx_mapping=OnnxMapping(inputs=tuple(inputs), outputs=node.output_values),
        )

    return converter


def install(registry_map=None):
    registry_map = (
        registry._CONVERTER_REGISTRY if registry_map is None else registry_map
    )
    saved = {}
    for op_type in ("Conv", "ConvTranspose"):
        for version in (1, 11):
            description = registry.OperationDescription(
                defs.ONNX_DOMAIN, op_type, version
            )
            original = registry_map[description]
            saved[description] = original
            registry_map[description] = make_wrapper(op_type, original)
    return saved
