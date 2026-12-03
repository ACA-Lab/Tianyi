"""Score ImageNet reconstructions with per-image PSNR, SSIM and paired polynomial KID."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cleanfid.fid import get_files_features
from cleanfid.inception_torchscript import InceptionV3W
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from evaluation.clean_fid.metrics import prepare_inception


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


def paired_kid(reference, reconstructed):
    def off_diagonal(x, y):
        kernel = (x @ y.T / x.shape[1] + 1) ** 3
        return float(kernel.sum() - np.trace(kernel))

    n = len(reference)
    pairs = n * (n - 1)
    return (
        off_diagonal(reference, reference) / pairs
        + off_diagonal(reconstructed, reconstructed) / pairs
        - 2 * off_diagonal(reference, reconstructed) / pairs
    )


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
    prepare_inception()
    torch.set_num_threads(4)
    extractor = InceptionV3W("/tmp", download=False, resize_inside=False).cpu().eval()
    ref, gen = (
        get_files_features(
            files,
            model=extractor,
            num_workers=0,
            batch_size=8,
            device=torch.device("cpu"),
            mode="clean",
        ).astype(np.float64)
        for files in paths
    )
    np.savez_compressed(
        args.output_dir / "kid_features.npz",
        reference_features=ref,
        reconstruction_features=gen,
    )
    mse, psnr, ssim = np.mean(scores, axis=0)
    summary = {
        "count": len(scores),
        "mean_mse_8bit": float(mse),
        "mean_psnr_db": float(psnr),
        "mean_ssim": float(ssim),
        "paired_kid": paired_kid(ref, gen),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
