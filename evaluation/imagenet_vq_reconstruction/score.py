"""Score ImageNet reconstructions with per-image PSNR, SSIM and paired polynomial KID."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from evaluation.clean_fid.paired import score_paired_files


def reconstruction_metrics(target, output):
    mse = np.mean((target.astype(np.float64) - output.astype(np.float64)) ** 2)
    psnr = peak_signal_noise_ratio(target, output, data_range=255)
    ssim = structural_similarity(
        target,
        output,
        data_range=255,
        channel_axis=-1,
        win_size=7,
        gaussian_weights=False,
    )
    return float(mse), float(psnr), float(ssim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in (args.output_dir / "images.jsonl").read_text().splitlines()
    ]
    paths = [
        [str(args.output_dir / role / row["file"]) for row in rows]
        for role in ("reference", "reconstructed")
    ]
    scores = []
    with (args.output_dir / "per_image.jsonl").open("w") as stream:
        for row, source, restored in zip(rows, *paths, strict=True):
            with Image.open(source) as target, Image.open(restored) as pred:
                mse, psnr, ssim = reconstruction_metrics(
                    np.asarray(target.convert("RGB")), np.asarray(pred.convert("RGB"))
                )
            scores.append((mse, psnr, ssim))
            stream.write(
                json.dumps(
                    {
                        "image_id": row["image_id"],
                        "mse": mse,
                        "psnr_db": psnr,
                        "ssim": ssim,
                    }
                )
                + "\n"
            )
    kid = score_paired_files(paths, args.output_dir / "kid_features.npz")
    mse, psnr, ssim = np.mean(scores, axis=0)
    summary = {
        "count": len(scores),
        "mean_mse_8bit": float(mse),
        "mean_psnr_db": float(psnr),
        "mean_ssim": float(ssim),
        "paired_kid": kid,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
