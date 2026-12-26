"""Reconstruct 96 bicubic portrait inputs and score full-frame RGB PSNR and SSIM."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from evaluation.commons_portraits.data import references


def rgb_metrics(target, output):
    target, output = np.asarray(target), np.asarray(output)
    mse = np.mean((target.astype(np.float64) - output.astype(np.float64)) ** 2)
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    ssim = structural_similarity(
        target,
        output,
        data_range=255,
        channel_axis=2,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    return psnr, float(ssim)


def main(model_package=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--platform", choices=("a100", "muxic500"), default="a100")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    models = {
        "a100": "tianyi.models",
        "muxic500": "tianyi.platforms.MUXI_C500",
    }
    package = model_package or models[args.platform]
    infer = import_module(f"{package}.{args.model}.infer")
    model_dir = Path(__file__).resolve().parents[2] / "tianyi" / "models" / args.model
    config = json.loads((model_dir / "config.json").read_text())
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = infer.load_model()
    scores = []
    with (args.output_dir / "per_sample.jsonl").open("w") as stream:
        for position, target in references():
            low = target.resize((128, 128), Image.Resampling.BICUBIC)
            sampling = {"seed": 42 + position} if config.get("seeded_upscale") else {}
            output = infer.upscale(model, low, **sampling)
            output.save(args.output_dir / f"{position:03d}.png")
            psnr, ssim = rgb_metrics(target, output)
            scores.append((psnr, ssim))
            stream.write(
                json.dumps({"position": position, "psnr_db": psnr, "ssim": ssim}) + "\n"
            )
    psnr, ssim = np.asarray(scores).T
    metrics = {
        "sample_count": len(scores),
        "mean_psnr_db": float(np.mean(psnr)),
        "median_psnr_db": float(np.median(psnr)),
        "mean_ssim": float(np.mean(ssim)),
        "median_ssim": float(np.median(ssim)),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
