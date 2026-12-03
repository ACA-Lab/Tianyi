"""Measure full-crop PSNR, Gaussian SSIM and pair-aware polynomial KID."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from evaluation.clean_fid.paired import score_paired_files


def pixel_scores(reference, prediction):
    mse = float(np.mean((reference.astype(np.float64) - prediction) ** 2))
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    ssim = structural_similarity(
        reference,
        prediction,
        channel_axis=-1,
        data_range=255,
        gaussian_weights=True,
        sigma=1.5,
        use_sample_covariance=False,
    )
    return mse, psnr, float(ssim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    files = [
        [str(args.output_dir / group / f"{i:04d}.png") for i in range(801, 901)]
        for group in ("reference", "reconstructions")
    ]
    scores = []
    with (args.output_dir / "per_image.jsonl").open("w") as stream:
        for ref, out in zip(*files):
            with Image.open(ref) as target, Image.open(out) as prediction:
                mse, psnr, ssim = pixel_scores(
                    np.asarray(target), np.asarray(prediction)
                )
            scores.append((psnr, ssim))
            stream.write(
                json.dumps(
                    {
                        "image": Path(ref).name,
                        "mse_rgb": mse,
                        "psnr_db": psnr,
                        "ssim": ssim,
                    }
                )
                + "\n"
            )
    psnr, ssim = np.mean(scores, axis=0)
    metrics = {
        "count": len(scores),
        "mean_psnr_db": float(psnr),
        "mean_ssim": float(ssim),
        "paired_kid": score_paired_files(files, args.output_dir / "kid_features.npz"),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
