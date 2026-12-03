"""Upscale a 64 × 64 RGB patch with the APISR GRL-GAN ONNX graph."""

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
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        hf_hub_download(**config["checkpoint"]),
        sess_options=options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("APISR requires the CUDA execution provider")
    session.disable_fallback()
    return session


def upscale(session, image):
    if image.size != (64, 64):
        raise ValueError("The exported APISR graph takes a 64 × 64 image")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    pixels = session.run(None, {"pixel_values": tensor})[0]
    if not np.isfinite(pixels).all():
        raise ValueError("APISR produced a non-finite pixel")
    output = np.clip(pixels[0].transpose(1, 2, 0), 0, 1)
    return Image.fromarray(np.rint(output * 255).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
