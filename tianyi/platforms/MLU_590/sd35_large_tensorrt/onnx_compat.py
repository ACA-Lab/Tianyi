"""Small compatibility layer for the operators present in the pinned SD3.5 graph."""

import numpy as np
import onnx
import torch
from onnx2torch.node_converters.registry import add_converter, get_converter
from onnx2torch.onnx_tensor import OnnxTensor
from onnx2torch.utils.common import OperationConverterResult, onnx_mapping_from_node


class Cast(torch.nn.Module):
    def __init__(self, dtype):
        super().__init__()
        self.dtype = dtype

    def forward(self, value):
        return value.to(self.dtype)


class ReduceMean(torch.nn.Module):
    def __init__(self, keepdims, noop_on_empty):
        super().__init__()
        self.keepdims = keepdims
        self.noop_on_empty = noop_on_empty

    def forward(self, value, axes=None):
        axes = axes.tolist() if axes is not None else []
        if not axes and self.noop_on_empty:
            return value
        return value.mean(
            dim=tuple(axes) if axes else tuple(range(value.ndim)), keepdim=self.keepdims
        )


def register_compatibility():
    for name, original in (("Reshape", 14), ("Shape", 15), ("Equal", 13)):
        add_converter(operation_type=name, version=19)(get_converter(name, original))

    resize = get_converter("Resize", 13)

    @add_converter(operation_type="Resize", version=19)
    def convert_resize(node, graph):
        attributes = node.attributes
        if (
            attributes.get("antialias", 0) != 0
            or "axes" in attributes
            or attributes.get("keep_aspect_ratio_policy", "stretch") != "stretch"
            or attributes.get("coordinate_transformation_mode")
            == "half_pixel_symmetric"
        ):
            raise NotImplementedError(
                f"Resize requires opset-19-only semantics: {attributes!r}"
            )
        return resize(node, graph)

    @add_converter(operation_type="Cast", version=19)
    def convert_cast(node, graph):
        dtypes = {
            onnx.TensorProto.BFLOAT16: torch.bfloat16,
            onnx.TensorProto.FLOAT: torch.float32,
            onnx.TensorProto.INT64: torch.int64,
            onnx.TensorProto.INT32: torch.int32,
            onnx.TensorProto.BOOL: torch.bool,
        }
        return OperationConverterResult(
            torch_module=Cast(dtypes[node.attributes["to"]]),
            onnx_mapping=onnx_mapping_from_node(node=node),
        )

    @add_converter(operation_type="ReduceMean", version=18)
    def convert_mean(node, graph):
        attributes = node.attributes
        return OperationConverterResult(
            torch_module=ReduceMean(
                bool(attributes.get("keepdims", 1)),
                bool(attributes.get("noop_with_empty_axes", 0)),
            ),
            onnx_mapping=onnx_mapping_from_node(node=node),
        )

    original_to_torch = OnnxTensor.to_torch

    def to_torch_exact(self):
        tensor = self.proto
        if tensor.data_type != onnx.TensorProto.BFLOAT16:
            return original_to_torch(self)
        if tensor.raw_data:
            bits = np.frombuffer(tensor.raw_data, dtype="<u2").copy()
        else:
            bits = np.asarray(tensor.int32_data, dtype=np.uint16)
        return torch.from_numpy(bits).view(torch.bfloat16).reshape(tuple(tensor.dims))

    OnnxTensor.to_torch = to_torch_exact
