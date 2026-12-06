"""Cartoonize an image with the White-box Cartoonizer graph adapted for C500."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx2torch import convert
from onnx2torch.node_converters.resize import OnnxResize
from PIL import Image

from tianyi.models.image_to_image import run_cli


class AsymmetricDouble(torch.nn.Module):
    """Blend neighboring pixels with the asymmetric coordinates in the ONNX graph."""

    def forward(self, pixels, roi=None, scales=None, sizes=None):
        if sizes is not None and sizes.numel():
            if sizes.tolist()[-2:] != [2 * size for size in pixels.shape[-2:]]:
                raise ValueError("Expected a 2× spatial resize")
        if scales is not None and scales.numel() and scales.tolist()[-2:] != [2, 2]:
            raise ValueError("Expected 2× spatial scales")

        right = torch.cat((pixels[..., 1:], pixels[..., -1:]), dim=-1)
        pixels = torch.stack((pixels, (pixels + right) * 0.5), dim=-1).flatten(-2)
        below = torch.cat((pixels[..., 1:, :], pixels[..., -1:, :]), dim=-2)
        return torch.stack((pixels, (pixels + below) * 0.5), dim=-2).flatten(-3, -2)


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    path = Path(checkpoint["path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != checkpoint["sha256"]:
        raise ValueError(f"Unexpected White-box Cartoonizer graph: {path}")
    model = convert(onnx.load(path))
    resize_layers = [
        name for name, module in model.named_modules() if isinstance(module, OnnxResize)
    ]
    if len(resize_layers) != 2:
        raise ValueError(
            "Expected two resize layers in the White-box Cartoonizer graph"
        )
    for name in resize_layers:
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, AsymmetricDouble())
    return model.eval().to("cuda:0")


def prepare_image(path):
    with Image.open(path) as source:
        bgr = np.asarray(source.convert("RGB"))[:, :, ::-1]
    height, width = bgr.shape[:2]
    if min(height, width) > 720:
        if height > width:
            height, width = int(720 * height / width), 720
        else:
            height, width = 720, int(720 * width / height)
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    cropped = resized[: height // 8 * 8, : width // 8 * 8]
    if not cropped.size:
        raise ValueError("The image must be at least 8 pixels in each dimension")
    return cropped.astype(np.float32)[None] / 127.5 - 1.0


def edit(model, request, sampling):
    inputs = prepare_image(request["image"])
    with torch.inference_mode():
        result = model(torch.from_numpy(inputs).to("cuda:0")).cpu().numpy()
    if result.shape != inputs.shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid cartoonizer output for {request['image']}")
    pixels = np.clip((result[0] + 1.0) * 127.5, 0, 255).astype(np.uint8)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)).save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
