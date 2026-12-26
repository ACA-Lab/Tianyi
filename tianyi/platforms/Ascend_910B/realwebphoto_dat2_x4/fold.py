"""Specialize the official graph to the DIV2K protocol and fold constant branches."""

from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import onnxruntime as ort


def fold(path):
    graph = onnx.load(path)
    for x, shape in (
        (graph.graph.input[0], (1, 3, 64, 64)),
        (graph.graph.output[0], (1, 3, 256, 256)),
    ):
        for dim, size in zip(x.type.tensor_type.shape.dim, shape):
            dim.dim_value = size
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    with TemporaryDirectory() as tmp:
        opt.optimized_model_filepath = str(Path(tmp) / "folded.onnx")
        ort.InferenceSession(
            graph.SerializeToString(), opt, providers=["CPUExecutionProvider"]
        )
        return onnx.load(opt.optimized_model_filepath).graph
