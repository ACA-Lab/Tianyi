"""Cartoonize an image with the White-box Cartoonizer graph adapted for C500."""

from pathlib import Path

import numpy as np
import onnx
import torch
from onnx2torch import convert

from tianyi.models.image_to_image import run_cli
from tianyi.models.whitebox_cartoonizer.infer import prepare_image, save_image

# MACA PyTorch exposes the container's mounted C500 through torch.cuda.
DEVICE = torch.device("cuda", 0)


class AsymmetricDouble(torch.nn.Module):
    """Apply the fixed 2× asymmetric linear resize from the exported graph."""

    def forward(self, pixels, roi=None, scales=None, sizes=None):
        right = torch.cat((pixels[..., 1:], pixels[..., -1:]), dim=-1)
        pixels = torch.stack((pixels, (pixels + right) * 0.5), dim=-1).flatten(-2)
        below = torch.cat((pixels[..., 1:, :], pixels[..., -1:, :]), dim=-2)
        return torch.stack((pixels, (pixels + below) * 0.5), dim=-2).flatten(-3, -2)


def load_pipeline(config):
    model = convert(onnx.load(config["checkpoint"]))
    model.set_submodule("Resize__120", AsymmetricDouble(), strict=True)
    model.set_submodule("Resize__165", AsymmetricDouble(), strict=True)
    return model.eval().to(DEVICE)


def edit(model, request, sampling):
    inputs = prepare_image(request["image"])
    with torch.inference_mode():
        result = model(torch.from_numpy(inputs).to(DEVICE)).cpu().numpy()
    if result.shape != inputs.shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid cartoonizer output for {request['image']}")
    save_image(result, request["output"])


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
