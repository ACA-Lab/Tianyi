"""Upscale a 128 × 128 RGB patch with Qualcomm Real-ESRGAN on MetaX C500."""

import json
from pathlib import Path

import onnx
import torch
from onnx2torch import convert
from onnx2torch.node_converters.registry import add_converter
from onnx2torch.node_converters.resize import OnnxResize
from onnx2torch.utils.common import OperationConverterResult, onnx_mapping_from_node

from tianyi.models.qai_realesrgan import download_model, model_input, output_image
from tianyi.models.sr_cli import main

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/qai_realesrgan_x4plus/config.json"
)


@add_converter(operation_type="Resize", version=19)
def convert_resize_v19(node, _graph):
    # The published graph uses nearest-neighbor resizing with floor coordinates.
    return OperationConverterResult(
        torch_module=OnnxResize(mode="nearest", align_corners=None, ignore_roi=True),
        onnx_mapping=onnx_mapping_from_node(node),
    )


def load_model():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads(CONFIG.read_text())
    return convert(onnx.load(download_model(config))).eval().to("cuda")


@torch.inference_mode()
def upscale(model, image):
    tensor = torch.from_numpy(model_input(image)).to("cuda")
    return output_image(model(tensor).cpu().numpy())


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
