"""Upscale RGB patches with the APISR GRL-GAN graph on MetaX C500."""

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from onnx2torch import convert

from tianyi.models.apisr_grl_gan_x4_onnx.infer import (
    download_model,
    model_input,
    output_image,
)
from tianyi.models.sr_cli import main


def prepare_graph(path):
    model = onnx.load(path)
    graph = model.graph
    shapes = {value.name: value for value in graph.value_info}
    # onnx2torch requires rank metadata and explicit optional Clip bounds.
    minimum, maximum = "clip_negative_infinity", "clip_positive_infinity"
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(-np.inf, dtype=np.float32), minimum),
            numpy_helper.from_array(np.array(np.inf, dtype=np.float32), maximum),
        ]
    )
    for node in graph.node:
        if node.op_type == "AveragePool":
            name = node.input[0]
            if name not in shapes:
                value = helper.make_tensor_value_info(
                    name, TensorProto.FLOAT, [None] * 4
                )
                graph.value_info.append(value)
                shapes[name] = value
            else:
                dims = shapes[name].type.tensor_type.shape.dim
                if not dims:
                    for axis in range(4):
                        dims.add().dim_param = f"unknown_{axis}"
        elif node.op_type == "Clip":
            node.input[1] = node.input[1] or minimum
            node.input[2] = node.input[2] or maximum
    return model


def load_model():
    return convert(prepare_graph(download_model())).eval().to("cuda")


@torch.inference_mode()
def upscale(model, image):
    tensor = torch.from_numpy(model_input(image)).to("cuda")
    return output_image(model(tensor).cpu().numpy())


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
