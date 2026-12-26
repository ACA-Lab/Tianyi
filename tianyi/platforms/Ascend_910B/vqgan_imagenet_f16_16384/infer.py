"""Reconstruct an image using the DALL-E Mini VQGAN checkpoint on Ascend 910B."""

import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps

from tianyi.models.sr_cli import main
from tianyi.models.vqgan_imagenet_f16_16384.torch_vqgan import (
    VQModel,
    load_weights,
)
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_model():
    config_file = (
        Path(__file__).resolve().parents[3]
        / "models"
        / "vqgan_imagenet_f16_16384"
        / "config.json"
    )
    config = json.loads(config_file.read_text())
    root = Path(snapshot_download(**config["model"]))
    use_fp32()
    model = VQModel(json.loads((root / "config.json").read_text()))
    load_weights(model, root / "flax_model.msgpack")
    return model.eval().to("npu:0")


def fit(image):
    return ImageOps.fit(
        image.convert("RGB"), (256, 256), method=Image.Resampling.LANCZOS
    )


@torch.inference_mode()
def reconstruct(model, image):
    pixels = np.asarray(fit(image), dtype=np.float32) / 255
    tensor = (
        torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).contiguous().to("npu:0")
    )
    codes = model.encode(tensor)
    decoded = model.decode_code(codes)[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)
    return Image.fromarray((decoded * 255).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, reconstruct, __doc__)
