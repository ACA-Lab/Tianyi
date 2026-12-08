"""Run the original DWPose graphs with PyTorch operators on MLU590."""

from types import SimpleNamespace

import numpy as np
import onnx
import torch
from fashn_vton.dwpose.dwpose import DWposeDetector
from fashn_vton.dwpose.wholebody import Wholebody
from onnx2torch import convert
from onnx2torch.node_converters import registry
from onnx2torch.node_converters.matmul import OnnxMatMul
from onnx2torch.utils.common import OnnxMapping, OperationConverterResult

POSE_MATMUL = (
    "MatMul_282",
    "MatMul_291",
    "MatMul_302",
    "MatMul_307",
    "MatMul_309",
    "MatMul_312",
    "MatMul_313",
)


class Clip(torch.nn.Module):
    def __init__(self, has_min, has_max):
        super().__init__()
        self.has_min = has_min
        self.has_max = has_max

    def forward(self, value, *bounds):
        if not bounds:
            return value
        lower = bounds[0] if self.has_min else None
        upper = bounds[int(self.has_min)] if self.has_max else None
        return torch.clamp(value, min=lower, max=upper)


def convert_clip(node, _graph):
    inputs = node.input_values
    has_min = len(inputs) > 1 and bool(inputs[1])
    has_max = len(inputs) > 2 and bool(inputs[2])
    return OperationConverterResult(
        torch_module=Clip(has_min, has_max),
        onnx_mapping=OnnxMapping(
            inputs=tuple(value for value in inputs if value), outputs=node.output_values
        ),
    )


def allow_pose_matmul_tf32(forward):
    def matmul(left, right):
        previous = torch.backends.mlu.matmul.allow_tf32
        try:
            torch.backends.mlu.matmul.allow_tf32 = True
            output = forward(left, right)
            torch.mlu.synchronize()
            return output
        finally:
            torch.backends.mlu.matmul.allow_tf32 = previous

    return matmul


class OnnxSession:
    def __init__(self, path, device, *, tf32_nodes=()):
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        for node in model.graph.node:
            if node.op_type == "Clip":
                while len(node.input) > 1 and not node.input[-1]:
                    node.input.pop()
        initializers = {value.name for value in model.graph.initializer}
        self.inputs = [
            value for value in model.graph.input if value.name not in initializers
        ]
        self.outputs = list(model.graph.output)
        self.device = device
        self.model = convert(model).eval().to(device)
        matmuls = {
            node.target: self.model.get_submodule(node.target)
            for node in self.model.graph.nodes
            if node.op == "call_module"
            and isinstance(self.model.get_submodule(node.target), OnnxMatMul)
        }
        if set(matmuls) != set(tf32_nodes):
            raise ValueError(f"Unexpected DWPose MatMul nodes in {path.name}")
        for module in matmuls.values():
            module.forward = allow_pose_matmul_tf32(module.forward)

    def get_inputs(self):
        return [
            SimpleNamespace(
                name=value.name,
                shape=tuple(
                    dim.dim_value or dim.dim_param
                    for dim in value.type.tensor_type.shape.dim
                ),
            )
            for value in self.inputs
        ]

    def get_outputs(self):
        return [SimpleNamespace(name=value.name) for value in self.outputs]

    @torch.inference_mode()
    def run(self, output_names, input_feed):
        tensors = [
            torch.from_numpy(
                np.asarray(
                    input_feed[value.name],
                    dtype=onnx.helper.tensor_dtype_to_np_dtype(
                        value.type.tensor_type.elem_type
                    ),
                )
            ).to(self.device)
            for value in self.inputs
        ]
        with torch.amp.autocast("mlu", enabled=False):
            values = self.model(*tensors)
        if isinstance(values, torch.Tensor):
            values = (values,)
        outputs = {
            spec.name: value.cpu().numpy()
            for spec, value in zip(self.outputs, values, strict=True)
        }
        names = output_names if output_names is not None else outputs
        return [outputs[name] for name in names]


def load_detector(weights, device):
    for version in (11, 12, 13):
        key = registry.OperationDescription(
            domain="", operation_type="Clip", version=version
        )
        registry._CONVERTER_REGISTRY.pop(key, None)
        registry.add_converter(operation_type="Clip", version=version)(convert_clip)
    pose = Wholebody.__new__(Wholebody)
    pose.session_det = OnnxSession(weights / "yolox_l.onnx", device)
    pose.session_pose = OnnxSession(
        weights / "dw-ll_ucoco_384.onnx", device, tf32_nodes=POSE_MATMUL
    )
    detector = DWposeDetector.__new__(DWposeDetector)
    detector.pose_estimation = pose
    return detector
