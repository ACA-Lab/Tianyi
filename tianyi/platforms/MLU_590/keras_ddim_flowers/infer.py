"""Generate 64 × 64 flower images with Keras DDIM on MLU590."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from onnx2torch import convert
from PIL import Image

CONFIG = Path(__file__).resolve().parents[3] / "models/keras_ddim_flowers/config.json"
DEVICE = "mlu:0"


@torch.inference_mode()
def generate(model, noise, sampling, normalization):
    steps = sampling["steps"]
    min_angle = torch.acos(torch.tensor(sampling["max_signal_rate"], device=DEVICE))
    max_angle = torch.acos(torch.tensor(sampling["min_signal_rate"], device=DEVICE))
    for step in range(steps):
        times = torch.ones((1, 1, 1, 1), device=DEVICE) - step / steps
        angle = min_angle + times * (max_angle - min_angle)
        noise_rate, signal_rate = torch.sin(angle), torch.cos(angle)
        first, second = model(noise, noise_rate, signal_rate)
        first_error = (second - (noise - noise_rate * first) / signal_rate).abs().mean()
        second_error = (
            (first - (noise - noise_rate * second) / signal_rate).abs().mean()
        )
        if first_error <= second_error:
            predicted_noise, predicted_image = first, second
        else:
            predicted_noise, predicted_image = second, first
        next_angle = min_angle + (times - 1 / steps) * (max_angle - min_angle)
        noise = (
            torch.cos(next_angle) * predicted_image
            + torch.sin(next_angle) * predicted_noise
        )
    if normalization:
        mean, variance = normalization
        predicted_image = mean + predicted_image * variance.sqrt()
    pixels = (predicted_image[0].clamp(0, 1) * 255).cpu().numpy().astype(np.uint8)
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    config = json.loads(CONFIG.read_text())
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=["saved_model.pb", "variables/*"]
    )
    with TemporaryDirectory(prefix="keras-ddim-") as directory:
        work = Path(directory)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tianyi.platforms.MLU_590.keras_ddim_flowers.prepare",
                snapshot,
                work,
                str(args.seed),
                str(args.count),
            ],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES": "",
                "TF_NUM_INTEROP_THREADS": "1",
                "TF_NUM_INTRAOP_THREADS": "1",
            },
            check=True,
        )
        graph = onnx.load(work / "model.onnx")
        latents = np.load(work / "noise.npy", allow_pickle=False)
        normalizer = work / "normalizer.json"
        stats = json.loads(normalizer.read_text()) if normalizer.is_file() else {}

    torch.set_float32_matmul_precision("high")
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    model = convert(graph).eval().to(DEVICE)
    normalization = (
        tuple(torch.tensor(stats[name], device=DEVICE) for name in ("mean", "variance"))
        if stats
        else ()
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, latent in enumerate(latents):
        image = generate(
            model,
            torch.from_numpy(latent).to(DEVICE),
            config["sampling"],
            normalization,
        )
        image.save(args.output_dir / f"flower_{index:03d}_seed_{args.seed + index}.png")


if __name__ == "__main__":
    main()
