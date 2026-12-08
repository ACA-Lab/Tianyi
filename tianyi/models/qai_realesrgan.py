"""Run Qualcomm's 128 × 128 FP32 Real-ESRGAN export with ONNX Runtime CUDA."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image


def download_model(config):
    root = Path(torch.hub.get_dir()) / "checkpoints" / "qaihub" / config["release"]
    root.mkdir(parents=True, exist_ok=True)
    model = root / config["onnx"]
    if not model.exists():
        archive = root / Path(config["url"]).name
        if not archive.exists():
            torch.hub.download_url_to_file(
                config["url"], str(archive), hash_prefix=config["sha256"]
            )
        with ZipFile(archive) as source:
            for path in (model.with_suffix(".data"), model):
                with NamedTemporaryFile(dir=root, delete=False) as file:
                    file.write(source.read(f"{archive.stem}/{path.name}"))
                os.replace(file.name, path)
    return model


def load(config_file):
    import onnxruntime as ort

    config = json.loads(config_file.read_text())
    model = download_model(config)
    cuda = {"use_tf32": int(config["use_tf32"])} if "use_tf32" in config else {}
    session = ort.InferenceSession(
        str(model), providers=[("CUDAExecutionProvider", cuda), "CPUExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "Real-ESRGAN requires the ONNX Runtime CUDA execution provider"
        )
    return session


def model_input(image):
    if image.size != (128, 128):
        raise ValueError("The Qualcomm ONNX export expects a 128 × 128 input")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    return rgb.transpose(2, 0, 1)[None]


def output_image(pred):
    pixels = (pred[0].transpose(1, 2, 0).clip(0, 1) * 255).round().astype(np.uint8)
    return Image.fromarray(pixels)


def upscale(session, image):
    pred = session.run(["upscaled_image"], {"image": model_input(image)})[0]
    return output_image(pred)
