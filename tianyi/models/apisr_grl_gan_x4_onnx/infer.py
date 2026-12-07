"""Upscale a 64 × 64 RGB patch with the APISR GRL-GAN ONNX graph."""

import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.sr_cli import main


def download_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return hf_hub_download(**config["checkpoint"])


def load_model():
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.enable_mem_pattern = False
    options.enable_mem_reuse = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        download_model(),
        sess_options=options,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("APISR requires the CUDA execution provider")
    session.disable_fallback()
    return session


def model_input(image):
    if image.size != (64, 64):
        raise ValueError("The exported APISR graph takes a 64 × 64 image")
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def output_image(pixels):
    if not np.isfinite(pixels).all():
        raise ValueError("APISR produced a non-finite pixel")
    output = np.clip(pixels[0].transpose(1, 2, 0), 0, 1)
    return Image.fromarray(np.rint(output * 255).astype(np.uint8))


def upscale(session, image):
    pixels = session.run(None, {"pixel_values": model_input(image)})[0]
    return output_image(pixels)


if __name__ == "__main__":
    main(load_model, upscale, __doc__)
