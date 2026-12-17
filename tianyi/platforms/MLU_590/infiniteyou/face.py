"""Run the five AntelopeV2 graphs through InsightFace on MLU590."""

from pathlib import Path
from types import SimpleNamespace

import onnx
import torch
from onnx2torch import convert


def node(value):
    shape = [dim.dim_param or dim.dim_value for dim in value.type.tensor_type.shape.dim]
    return SimpleNamespace(name=value.name, shape=shape, type="tensor(float)")


class FaceSession:
    def __init__(self, model_path, providers=None, provider_options=None):
        self.path = Path(model_path)
        graph = onnx.load(self.path).graph
        self.inputs = [node(x) for x in graph.input]
        self.outputs = [node(x) for x in graph.output]
        self.model = None

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    _providers = ["MLU"]
    _provider_options = {"MLU": {"use_tf32": "1"}}

    @torch.inference_mode()
    def run(self, output_names, input_feed):
        if self.model is None:
            # FaceAnalysis builds three detectors. Convert only graphs it calls.
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                model = convert(onnx.load(self.path), attach_onnx_mapping=True)
            self.model = model.eval().to("mlu:0")
        inputs = [torch.from_numpy(input_feed[x.name]).to("mlu:0") for x in self.inputs]
        # The A100 ONNX provider uses TF32 independently of the FLUX pipeline.
        previous = torch.backends.mlu.matmul.allow_tf32
        try:
            torch.backends.mlu.matmul.allow_tf32 = True
            values = self.model(*inputs)
        finally:
            torch.backends.mlu.matmul.allow_tf32 = previous
        if len(self.outputs) == 1:
            values = [values]
        result = {
            x.name: v.cpu().numpy() for x, v in zip(self.outputs, values, strict=True)
        }
        return [result[name] for name in output_names or result]
