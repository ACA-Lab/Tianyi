"""Run InsightFace's AntelopeV2 networks as PyTorch graphs on MLU."""

import importlib
from contextlib import contextmanager
from types import SimpleNamespace

import onnx
import torch
from onnx2torch import convert


def describe(value):
    dims = value.type.tensor_type.shape.dim
    shape = [
        dim.dim_value if dim.HasField("dim_value") else dim.dim_param for dim in dims
    ]
    return SimpleNamespace(name=value.name, shape=shape, type="tensor(float)")


class FaceSession:
    def __init__(self, model_path, **kwargs):
        self.model_path = str(model_path)
        self._providers = ["torch_mlu"]
        self._provider_options = {"torch_mlu": {}}
        graph = onnx.load(self.model_path).graph
        self.inputs = [describe(value) for value in graph.input]
        self.outputs = [describe(value) for value in graph.output]
        self.model = None

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    def get_providers(self):
        return self._providers

    def get_provider_options(self):
        return self._provider_options

    def run(self, output_names, input_feed, run_options=None):
        if self.model is None:
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                model = convert(onnx.load(self.model_path), attach_onnx_mapping=True)
            self.model = model.eval().to("mlu:0")

        tensor = torch.from_numpy(input_feed[self.inputs[0].name]).to("mlu:0")
        # Only the converted FP32 face graphs use TF32 matmul.
        previous = torch.backends.mlu.matmul.allow_tf32
        try:
            torch.backends.mlu.matmul.allow_tf32 = True
            with torch.inference_mode():
                values = self.model(tensor)
                torch.mlu.synchronize()
        finally:
            torch.backends.mlu.matmul.allow_tf32 = previous

        if isinstance(values, torch.Tensor):
            values = [values]
        arrays = {
            item.name: value.cpu().contiguous().numpy()
            for item, value in zip(self.outputs, values, strict=True)
        }
        return [arrays[name].copy() for name in output_names or arrays]


@contextmanager
def face_sessions():
    zoo = importlib.import_module("insightface.model_zoo.model_zoo")
    original = zoo.PickableInferenceSession
    try:
        zoo.PickableInferenceSession = FaceSession
        yield
    finally:
        zoo.PickableInferenceSession = original
