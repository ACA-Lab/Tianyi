"""Cartoonize an image with the White-box SavedModel on MLU590."""

from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx2torch import convert
from onnx2torch.node_converters.resize import OnnxResize
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

from .export import prepare_graph

MODEL = Path(__file__).resolve().parents[3] / "models" / "whitebox_cartoonizer"


class AsymmetricLinearResize(torch.nn.Module):
    def forward(self, image, roi=None, scales=None, sizes=None):
        batch, channels, height, width = image.shape
        if sizes is None or tuple(sizes.tolist()) != (
            batch,
            channels,
            height * 2,
            width * 2,
        ):
            raise ValueError(
                "White-box resize expects explicit doubled spatial dimensions"
            )
        if roi is not None and roi.numel():
            raise ValueError("White-box resize expects an empty ROI")

        # ResizeBilinear with align_corners=False and half_pixel_centers=False.
        y = torch.arange(height * 2, device=image.device, dtype=torch.float32) * 0.5
        x = torch.arange(width * 2, device=image.device, dtype=torch.float32) * 0.5
        y0, x0 = y.floor().long(), x.floor().long()
        y1 = (y0 + 1).clamp(max=height - 1)
        x1 = (x0 + 1).clamp(max=width - 1)
        wy = (y - y0.to(y.dtype)).view(1, 1, height * 2, 1)
        wx = (x - x0.to(x.dtype)).view(1, 1, 1, width * 2)
        left = image.index_select(3, x0)
        right = image.index_select(3, x1)
        horizontal = left + (right - left) * wx
        top = horizontal.index_select(2, y0)
        bottom = horizontal.index_select(2, y1)
        return top + (bottom - top) * wy


def load_pipeline(config):
    set_precision()
    graph = onnx.load(prepare_graph(config["snapshot"]))
    network = convert(graph).eval()
    resize_nodes = [
        name for name, node in network.named_modules() if isinstance(node, OnnxResize)
    ]
    if len(resize_nodes) != 2:
        raise ValueError(f"Expected two White-box resize nodes, got {resize_nodes}")
    for name in resize_nodes:
        network.set_submodule(name, AsymmetricLinearResize())
    return network.to("mlu:0")


@torch.inference_mode()
def edit(network, request, sampling):
    with Image.open(request["image"]) as source:
        bgr = np.asarray(source.convert("RGB"))[:, :, ::-1]
    height, width = bgr.shape[:2]
    if min(height, width) > 720:
        if height > width:
            height, width = int(720 * height / width), 720
        else:
            height, width = 720, int(720 * width / height)
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    cropped = bgr[: height // 8 * 8, : width // 8 * 8]
    inputs = cropped.astype(np.float32)[None] / 127.5 - 1.0
    raw = network(torch.from_numpy(inputs).to("mlu:0"))[0].cpu().numpy()
    pixels = np.clip((raw + 1.0) * 127.5, 0, 255).astype(np.uint8)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, MODEL / "config.json", __doc__, prompt_required=False)
