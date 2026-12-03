"""Measure full-frame RGB PSNR and Gaussian-window SSIM on ten ISS photographs."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def rgb_metrics(target, output):
    ref, pred = np.asarray(target), np.asarray(output)
    psnr = peak_signal_noise_ratio(ref, pred, data_range=255)
    ssim = structural_similarity(
        ref,
        pred,
        data_range=255,
        channel_axis=-1,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    return float(psnr), float(ssim)


def score(output):
    rows = []
    for i in range(10):
        name = f"{i:03d}.png"
        with Image.open(output / "reference" / name) as image:
            target = image.convert("RGB")
        with Image.open(output / "upscaled" / name) as image:
            psnr, ssim = rgb_metrics(target, image.convert("RGB"))
        rows.append({"image": name, "seed": 42 + i, "psnr_db": psnr, "ssim": ssim})
    means = {
        f"mean_{metric}": float(np.mean([r[metric] for r in rows]))
        for metric in ("psnr_db", "ssim")
    }
    (output / "metrics.json").write_text(
        json.dumps({"samples": rows, **means}, indent=2) + "\n"
    )
    print(json.dumps(means))


if __name__ == "__main__":
    score(Path("/outputs"))
