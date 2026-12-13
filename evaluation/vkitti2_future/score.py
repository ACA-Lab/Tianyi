"""Score each future frame and average the metrics equally across the 15 videos."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path("/outputs")


def reference_image(path, width, height):
    with Image.open(path) as image:
        image = image.convert("RGB")
    w, h = image.size
    target = width / height
    if w / h > target:
        crop = int(target * h)
        left = (w - crop) // 2
        image = image.crop((left, 0, left + crop, h))
    elif w / h < target:
        crop = int(w / target)
        top = (h - crop) // 2
        image = image.crop((0, top, w, top + crop))
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))


def score(root):
    sequences = json.loads(Path(__file__).with_name("sequences.json").read_text())
    frames = []
    videos = []
    for position, case in enumerate(sequences):
        frame_scores = []
        for frame in range(1, len(case["frames"])):
            pred_path = (
                root / "generated/images" / f"IMG_{position:06d}_{frame:04d}.png"
            )
            with Image.open(pred_path) as image:
                pred = np.asarray(image.convert("RGB"))
            if pred.shape != (384, 768, 3):
                raise ValueError(
                    f"Unexpected output shape for {pred_path}: {pred.shape}"
                )
            ref = reference_image(
                root / "reference" / f"{position:02d}/{frame:02d}.jpg", 768, 384
            )
            frame_scores.append(
                {
                    "position": position,
                    "seed": 42 + position,
                    "sequence": case["sequence"],
                    "frame": frame,
                    "psnr_db": float(
                        peak_signal_noise_ratio(ref, pred, data_range=255)
                    ),
                    "ssim": float(
                        structural_similarity(
                            ref,
                            pred,
                            channel_axis=-1,
                            gaussian_weights=True,
                            sigma=1.5,
                            use_sample_covariance=False,
                            data_range=255,
                        )
                    ),
                }
            )
        frames.extend(frame_scores)
        videos.append(
            {
                "sequence": case["sequence"],
                "mean_psnr_db": float(
                    np.mean([row["psnr_db"] for row in frame_scores])
                ),
                "mean_ssim": float(np.mean([row["ssim"] for row in frame_scores])),
            }
        )
    result = {
        "frames_scored": len(frames),
        "videos": videos,
        "macro_mean_psnr_db": float(np.mean([row["mean_psnr_db"] for row in videos])),
        "macro_mean_ssim": float(np.mean([row["mean_ssim"] for row in videos])),
    }
    with (root / "frame_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows(frames)
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    score(ROOT)
