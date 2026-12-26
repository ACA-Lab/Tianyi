"""Score paired VA-VAE reconstructions with PyTorch FID, KID and pixel metrics."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_fid.fid_score import calculate_frechet_distance
from skimage.metrics import structural_similarity

from evaluation.pytorch_fid_features import kernel, load_inception


def distribution_metrics(real, reconstructed):
    fid = calculate_frechet_distance(
        real.mean(0),
        np.cov(real, rowvar=False),
        reconstructed.mean(0),
        np.cov(reconstructed, rowvar=False),
    )
    rr = kernel(real, real)
    gg = kernel(reconstructed, reconstructed)
    rg = kernel(real, reconstructed)
    n = len(real)
    kid = (
        (rr.sum() - np.trace(rr)) / (n * (n - 1))
        + (gg.sum() - np.trace(gg)) / (n * (n - 1))
        - 2 * rg.mean()
    )
    return {
        "fid_pytorch_fid_0_3_0": float(fid),
        "kid": float(kid),
        "kid_x1000": float(kid * 1000),
    }


def pixel_metrics(reference, reconstruction):
    delta = reference.astype(np.float64) - reconstruction
    mse = np.mean(delta**2)
    return {
        "mae_uint8": float(np.mean(np.abs(delta))),
        "psnr_db": float(10 * np.log10(255.0**2 / mse)),
        "ssim": float(
            structural_similarity(
                reference, reconstruction, channel_axis=2, data_range=255
            )
        ),
    }


@torch.inference_mode()
def main(*, device="cuda"):
    output = Path("/outputs")
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    model = load_inception(device)
    rows, real, reconstructed = [], [], []
    for reference in manifest["references"]:
        source = output / "references" / reference["file"]
        target = output / "reconstructions" / f"{source.stem}.png"
        with Image.open(source) as source_image, Image.open(target) as target_image:
            source_rgb = np.asarray(source_image.convert("RGB"))
            target_rgb = np.asarray(target_image.convert("RGB"))
            rows.append(
                {
                    "image": reference["source"],
                    **pixel_metrics(source_rgb, target_rgb),
                }
            )
            for rgb, features in ((source_rgb, real), (target_rgb, reconstructed)):
                tensor = (
                    torch.from_numpy(rgb.copy())
                    .permute(2, 0, 1)
                    .float()
                    .unsqueeze(0)
                    .to(device)
                    / 255
                )
                features.append(model(tensor)[0].flatten().cpu().numpy())
    real = np.asarray(real, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    summary = {
        "n": len(rows),
        **{
            f"paired_{name}_mean": float(np.mean([row[name] for row in rows]))
            for name in ("mae_uint8", "psnr_db", "ssim")
        },
        **distribution_metrics(real, reconstructed),
    }
    (output / "per_image.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    np.savez_compressed(
        output / "inception_features.npz", real=real, reconstruction=reconstructed
    )
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
