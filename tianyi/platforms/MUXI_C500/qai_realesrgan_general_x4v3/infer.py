"""Upscale RGB patches with Qualcomm Real-ESRGAN General x4v3 on MetaX C500."""

import json
from pathlib import Path

import onnx
import torch
from onnx2torch import convert
from onnx2torch.node_converters.registry import add_converter, get_converter

from tianyi.models.qai_realesrgan import download_model, model_input, output_image
from tianyi.models.qai_realesrgan_general_x4v3 import infer as reference
from tianyi.models.sr_cli import main


@add_converter(operation_type="Resize", version=19)
def convert_resize(node, graph):
    # This graph uses the scales input already supported by the v13 converter.
    return get_converter("Resize", 13)(node, graph)


def load_model():
    config = json.loads(Path(reference.__file__).with_name("config.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return convert(onnx.load(download_model(config))).eval().to("cuda")


@torch.inference_mode()
def upscale(model, image):
    tensor = torch.from_numpy(model_input(image)).to("cuda")
    return output_image(model(tensor).cpu().numpy())


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
