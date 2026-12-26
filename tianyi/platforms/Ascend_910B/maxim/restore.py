"""Cache the final MAXIM stage for 256 × 256 RGB crops."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import constants, snapshot_download
from PIL import Image

from tianyi.platforms.Ascend_910B.device import use_fp32

from .graph import Maxim


def convert(snapshot):
    cache = Path(constants.HF_HOME) / "maxim" / snapshot["revision"]
    path = cache / "opset13.onnx"
    if path.is_file():
        return path
    folder = snapshot_download(**snapshot)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        output = Path(tmp) / path.name
        result = subprocess.run(
            [
                sys.executable,
                Path(__file__).with_name("convert.py"),
                "--opset",
                "13",
                "--saved-model",
                folder,
                "--output",
                output,
            ],
            env={
                **os.environ,
                "PYTHONPATH": "/opt/maxim",
                "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                "TF_NUM_INTRAOP_THREADS": "4",
                "TF_NUM_INTEROP_THREADS": "2",
            },
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        output.replace(path)
    return path


def load(config):
    path = convert(config["snapshot"])
    use_fp32()
    return Maxim(path, "npu:0")


@torch.inference_mode()
def restore(model, image):
    if image.size != (256, 256):
        raise ValueError("MAXIM expects a 256 × 256 image")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    pixels = model(torch.from_numpy(rgb[None]).to(model.device))[0].cpu().numpy()
    if pixels.shape != rgb.shape or not np.isfinite(pixels).all():
        raise ValueError("Invalid MAXIM final-stage reconstruction")
    return Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
