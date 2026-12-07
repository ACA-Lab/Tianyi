"""Enhance low-light RGB images with Keras Zero-DCE on MLU590."""

from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).parents[3] / "models" / "keras_zero_dce" / "config.json"
DEVICE = "mlu:0"


def load_pipeline(config):
    from tensorflow.train import load_checkpoint

    snapshot = Path(snapshot_download(**config["snapshot"]))
    reader = load_checkpoint(str(snapshot / "variables" / "variables"))
    convolutions = []
    for index in range(7):
        prefix = f"layer_with_weights-{index}"
        kernel = reader.get_tensor(f"{prefix}/kernel/.ATTRIBUTES/VARIABLE_VALUE")
        bias = reader.get_tensor(f"{prefix}/bias/.ATTRIBUTES/VARIABLE_VALUE")
        # TensorFlow stores convolution kernels as HWIO and PyTorch uses OIHW.
        weight = torch.from_numpy(kernel.transpose(3, 2, 0, 1).copy()).to(DEVICE)
        convolutions.append((weight, torch.from_numpy(bias).to(DEVICE)))

    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return convolutions


@torch.inference_mode()
def enhance(convolutions, pixels):
    image = torch.from_numpy((pixels / 255.0)[None]).to(DEVICE)
    x = image.permute(0, 3, 1, 2)
    first = F.relu(F.conv2d(x, *convolutions[0], padding=1))
    second = F.relu(F.conv2d(first, *convolutions[1], padding=1))
    third = F.relu(F.conv2d(second, *convolutions[2], padding=1))
    fourth = F.relu(F.conv2d(third, *convolutions[3], padding=1))
    fifth = F.relu(F.conv2d(torch.cat((fourth, third), 1), *convolutions[4], padding=1))
    sixth = F.relu(F.conv2d(torch.cat((fifth, second), 1), *convolutions[5], padding=1))
    curves = torch.tanh(
        F.conv2d(torch.cat((sixth, first), 1), *convolutions[6], padding=1)
    )
    for curve in curves.permute(0, 2, 3, 1).split(3, dim=-1):
        image = image + curve * (image.square() - image)
    return image[0].cpu().numpy()


def edit(model, request, sampling):
    with Image.open(request["image"]) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((enhance(model, pixels) * 255).astype(np.uint8)).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__, prompt_required=False)
