"""Upscale an RGB photograph with the published RealWebPhoto v4 DAT2 ONNX graph."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.sr_cli import main


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.enable_mem_reuse = False
    session = ort.InferenceSession(
        hf_hub_download(**config["checkpoint"]),
        sess_options=options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("RealWebPhoto requires ONNX Runtime's CUDA provider")
    session.disable_fallback()
    return session


def upscale(session, image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    pixels = output[0].transpose(1, 2, 0).clip(0, 1)
    return Image.fromarray((pixels * 255).round().astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
