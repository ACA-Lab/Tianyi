"""Run the single-input InsightFace and LivePortrait ONNX graphs on MLU590."""

import logging
from dataclasses import dataclass

import numpy as np
import onnx
import torch
from onnx2torch import convert


@dataclass
class TensorInfo:
    name: str
    shape: list


def tensor_info(value):
    dims = value.type.tensor_type.shape.dim
    shape = [d.dim_value if d.HasField("dim_value") else d.dim_param for d in dims]
    return TensorInfo(value.name, shape)


def set_default_logger_severity(level):
    logging.getLogger("onnx2torch").setLevel(10 * (level + 1))


class InferenceSession:
    def __init__(self, model_path, *args, **kwargs):
        graph = onnx.load(model_path)
        self.model = convert(graph).eval().to("mlu:0")
        self.inputs = [tensor_info(value) for value in graph.graph.input]
        self.outputs = [tensor_info(value) for value in graph.graph.output]

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_providers(self):
        return ["MLUExecutionProvider"]

    @torch.inference_mode()
    def run(self, output_names, input_feed):
        (source,) = self.inputs
        array = np.ascontiguousarray(input_feed[source.name])
        result = self.model(torch.from_numpy(array).to("mlu:0"))
        if isinstance(result, torch.Tensor):
            result = (result,)
        outputs = {
            info.name: tensor.float().cpu().numpy()
            for info, tensor in zip(self.outputs, result, strict=True)
        }
        if output_names is None:
            return list(outputs.values())
        return [outputs[name] for name in output_names]
