"""Enhance low-light photographs with Zero-DCE on MetaX C500."""

from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    tf.config.set_visible_devices([], "GPU")
    model = tf.saved_model.load(snapshot_download(**config["snapshot"]))
    variables = {
        variable.name.removesuffix(":0"): variable.numpy()
        for variable in model.variables
    }
    return [
        (
            torch.from_numpy(
                variables[f"conv2d_{layer}/kernel"].transpose(3, 2, 0, 1).copy()
            ).to("cuda:0"),
            torch.from_numpy(variables[f"conv2d_{layer}/bias"]).to("cuda:0"),
        )
        for layer in range(14, 21)
    ]


@torch.inference_mode()
def edit(weights, request, sampling):
    with Image.open(request["image"]) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous()
    image = image.to(weights[0][0].device)

    def conv(value, layer):
        return F.conv2d(value, *weights[layer], padding=1)

    x1 = F.relu(conv(image, 0))
    x2 = F.relu(conv(x1, 1))
    x3 = F.relu(conv(x2, 2))
    x4 = F.relu(conv(x3, 3))
    x5 = F.relu(conv(torch.cat((x4, x3), dim=1), 4))
    x6 = F.relu(conv(torch.cat((x5, x2), dim=1), 5))
    curves = torch.tanh(conv(torch.cat((x6, x1), dim=1), 6))
    for curve in curves.chunk(8, dim=1):
        image = image + curve * (image.square() - image)

    rgb = image[0].permute(1, 2, 0).cpu().numpy()
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(output)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/keras_zero_dce/config.json"
    run_cli(load_pipeline, edit, config, __doc__, prompt_required=False)
