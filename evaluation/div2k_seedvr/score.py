"""Score restored DIV2K crops on full-frame RGB PSNR and uniform-window SSIM."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def rgb_metrics(target, output):
    x, y = np.asarray(target), np.asarray(output)
    mse = float(np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2))
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    ssim = structural_similarity(
        x,
        y,
        data_range=255,
        channel_axis=2,
        win_size=7,
        gaussian_weights=False,
        use_sample_covariance=True,
    )
    return psnr, float(ssim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    scores = []
    with (args.output_dir / "patches.jsonl").open("w") as rows:
        for i in range(100):
            name = f"{801 + i:04d}.png"
            with (
                Image.open(args.output_dir / "reference" / name) as target,
                Image.open(args.output_dir / "restored" / name) as result,
            ):
                psnr, ssim = rgb_metrics(target, result)
            scores.append((psnr, ssim))
            rows.write(
                json.dumps(
                    {"image": name, "seed": 42 + i, "psnr_db": psnr, "ssim": ssim}
                )
                + "\n"
            )
    psnr, ssim = np.mean(scores, axis=0)
    summary = {
        "count": len(scores),
        "mean_psnr_db": float(psnr),
        "mean_ssim": float(ssim),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
