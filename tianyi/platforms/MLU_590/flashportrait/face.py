"""Run the two FlashPortrait face networks through ONNX2Torch on MLU."""

from types import SimpleNamespace

import onnx
import torch
from onnx2torch import convert


def name_nodes(graph):
    # ONNX allows empty and duplicate names. FX needs a unique module per node.
    used = {node.name for node in graph.node}
    seen = set()
    for index, node in enumerate(graph.node):
        if not node.name or node.name in seen:
            name = f"face_node_{index}"
            while name in used:
                name += "_"
            node.name = name
            used.add(name)
        seen.add(node.name)


class FaceSession:
    def __init__(self, path):
        model = onnx.load(path)
        onnx.checker.check_model(model)
        name_nodes(model.graph)
        self.inputs = [SimpleNamespace(name=x.name) for x in model.graph.input]
        self.outputs = [SimpleNamespace(name=x.name) for x in model.graph.output]
        try:
            network = convert(model)
        except RuntimeError as error:
            if "ValueType.UNKNOWN" not in str(error):
                raise
            network = convert(onnx.shape_inference.infer_shapes(model))
        self.model = network.eval().to("mlu")

    def get_inputs(self):
        return self.inputs

    def get_outputs(self):
        return self.outputs

    @torch.inference_mode()
    def run(self, names, feeds):
        tensor = torch.from_numpy(feeds[self.inputs[0].name]).to("mlu")
        results = self.model(tensor)
        if isinstance(results, torch.Tensor):
            results = (results,)
        outputs = {
            item.name: value for item, value in zip(self.outputs, results, strict=True)
        }
        return [outputs[name].cpu().numpy() for name in names or outputs]
