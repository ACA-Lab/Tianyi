"""Deblur a 256 × 256 RGB crop with MAXIM S-3 on MLU590."""

import argparse
import json
import os
import subprocess
import sys
import warnings
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import constants, snapshot_download
from onnx2torch import convert
from onnx2torch.node_converters.resize import OnnxResize
from PIL import Image

from .adapt_graph import adapt
from .resize import MLUTriangleResize, TfHalfPixelNearestResize


def cached_graph(snapshot, cache_name):
    cache = Path(constants.HF_HOME) / "tianyi" / cache_name
    cache.mkdir(parents=True, exist_ok=True)
    graph = cache / f"{snapshot['revision']}-opset17-mlu.onnx"
    if not graph.is_file():
        checkpoint = snapshot_download(**snapshot)
        with TemporaryDirectory(dir=cache) as tmp:
            exported = Path(tmp) / "maxim.onnx"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tf2onnx.convert",
                    "--saved-model",
                    checkpoint,
                    "--opset",
                    "17",
                    "--output",
                    str(exported),
                ],
                env={
                    **os.environ,
                    "PYTHONPATH": "/opt/tianyi/maxim-export",
                    "CUDA_VISIBLE_DEVICES": "",
                    "TF_NUM_INTEROP_THREADS": "1",
                    "TF_NUM_INTRAOP_THREADS": "1",
                },
                check=True,
            )
            onnx.save(adapt(onnx.load(exported)), exported)
            exported.replace(graph)
    return graph


def load_model():
    config = files("tianyi.models.maxim_s3_gopro") / "config.json"
    snapshot = json.loads(config.read_text())["snapshot"]
    return load_maxim(snapshot, "maxim-s3-gopro", MLUTriangleResize)


def load_maxim(snapshot, cache_name, triangle):
    graph = onnx.load(cached_graph(snapshot, cache_name))
    output = [item.name for item in graph.graph.output].index(
        "tf.__operators__.add_395"
    )
    model = convert(graph).eval()
    counts = {"linear": 0, "nearest": 0}
    kernels = {"linear": triangle, "nearest": TfHalfPixelNearestResize}
    for parent in model.modules():
        for name, node in parent.named_children():
            if isinstance(node, OnnxResize):
                setattr(parent, name, kernels[node.onnx_mode]())
                counts[node.onnx_mode] += 1
    if counts != {"linear": 54, "nearest": 2}:
        raise ValueError(f"Unexpected MAXIM resize counts {counts}")
    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    return model.to("mlu:0"), output


@torch.inference_mode()
def restore_image(model, image):
    network, output = model
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    if rgb.shape != (256, 256, 3):
        raise ValueError("MAXIM S-3 expects a 256 × 256 RGB crop")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")
        warnings.filterwarnings(
            "error",
            message=r"The operator .* is not currently supported on the MLU backend.*",
        )
        pixels = network(torch.from_numpy(rgb[None]).to("mlu:0"))[output][0]
    if pixels.device.type != "mlu" or pixels.dtype != torch.float32:
        raise ValueError("Expected FP32 MAXIM output on MLU")
    pixels = pixels.cpu().numpy()
    if pixels.shape != rgb.shape or not np.isfinite(pixels).all():
        raise ValueError("Invalid MAXIM final-stage reconstruction")
    return Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))


def deblur(model, image):
    return restore_image(model, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = load_model()
    with Image.open(args.image) as image:
        result = deblur(model, image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
