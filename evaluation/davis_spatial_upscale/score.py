"""Compute full-frame RGB SSIM and PSNR for LTX, its VAE, and interpolation baselines."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from evaluation.davis_spatial_upscale.data import windows


def gaussian(image):
    return cv2.GaussianBlur(image, (11, 11), 1.5)


def frame_metrics(target, prediction):
    x = np.asarray(target, dtype=np.float64)
    y = np.asarray(prediction, dtype=np.float64)
    mu_x, mu_y = gaussian(x), gaussian(y)
    cov = gaussian(x * y) - mu_x * mu_y
    var_x = gaussian(x * x) - mu_x**2
    var_y = gaussian(y * y) - mu_y**2
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * cov + c2)) / (
        (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    )
    mse = float(np.mean((x - y) ** 2))
    return {
        "mse": mse,
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "ssim": float(ssim.mean()),
    }


@torch.inference_mode()
def roundtrip(infer, pipe, frames):
    width, height = frames[0].size
    video = pipe.video_processor.preprocess_video(frames, height=height, width=width)
    latents = pipe.vae.encode(
        video.to(device=pipe.device, dtype=pipe.vae.dtype)
    ).latent_dist.mode()
    return infer.decode(pipe, latents)


def mean_metrics(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    pipe = infer.load_model()
    clips = []
    with (args.output_dir / "frames.jsonl").open("w") as log:
        for index, (sequence, start, targets, low) in enumerate(windows()):
            folder = args.output_dir / f"{sequence}-{start:03d}"
            methods = {
                "upscaled": infer.upscale(pipe, low, 42 + index),
                "vae_roundtrip": roundtrip(infer, pipe, targets),
                "bicubic": [
                    frame.resize((832, 448), Image.Resampling.BICUBIC) for frame in low
                ],
                "lanczos": [
                    frame.resize((832, 448), Image.Resampling.LANCZOS) for frame in low
                ],
            }
            clip = {}
            for method, frames in methods.items():
                infer.save_frames(frames, folder / method)
                metrics = []
                for offset, (target, frame) in enumerate(
                    zip(targets, frames, strict=True)
                ):
                    result = frame_metrics(target, frame)
                    metrics.append(result)
                    log.write(
                        json.dumps(
                            {
                                "sequence": sequence,
                                "start": start,
                                "frame": start + offset,
                                "method": method,
                                **result,
                            }
                        )
                        + "\n"
                    )
                clip.update(
                    {
                        f"{method}_{key}": value
                        for key, value in mean_metrics(metrics).items()
                    }
                )
            clips.append(clip)
    metrics = {"windows": len(clips), "frames": 33 * len(clips), **mean_metrics(clips)}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
