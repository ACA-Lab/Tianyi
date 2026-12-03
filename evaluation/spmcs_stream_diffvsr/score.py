"""Score all SPMCS frames and the original central-frame subset in BT.601 Y."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import conv2d

from evaluation.spmcs_stream_diffvsr.prepare import records
from evaluation.zip_members import file_hash


def ssim_y(x, y):
    positions = torch.linspace(-5, 5, 11, dtype=torch.float64)
    weights = torch.exp(-positions.square() / (2 * 1.5**2))
    weights /= weights.sum()
    kernel = torch.outer(weights, weights)[None, None]
    a, b = (torch.from_numpy(array.astype(np.float64))[None, None] for array in (x, y))
    u, v = conv2d(a, kernel), conv2d(b, kernel)
    var_a = conv2d(a * a, kernel) - u * u
    var_b = conv2d(b * b, kernel) - v * v
    covariance = conv2d(a * b, kernel) - u * v
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(
        (
            (2 * u * v + c1)
            * (2 * covariance + c2)
            / ((u * u + v * v + c1) * (var_a + var_b + c2))
        ).mean()
    )


def score_frame(prediction, reference):
    with Image.open(prediction) as image:
        x = np.asarray(
            image.convert("RGB").convert("YCbCr").getchannel("Y"), dtype=np.float32
        )
    if x.shape != (528, 960):
        raise ValueError(f"Expected a 960×528 restoration for {prediction}")
    with Image.open(reference) as image:
        target = image.convert("RGB").resize((960, 528), Image.Resampling.LANCZOS)
        y = np.asarray(target.convert("YCbCr").getchannel("Y"), dtype=np.float32)
    mse = float(np.mean((x - y) ** 2, dtype=np.float64))
    return {
        "psnr_y_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "ssim_y": ssim_y(x, y),
    }


def means(rows):
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("psnr_y_db", "ssim_y")
    }


def summarize(frames):
    clips = {}
    for frame in frames:
        clips.setdefault(frame["sequence"], []).append(frame)
    central = [
        sorted(rows, key=lambda row: row["frame"])[len(rows) // 2]
        for rows in clips.values()
    ]
    return {
        "sequence_count": len(clips),
        "frame_count": len(frames),
        "all_frame_macro_mean": means(frames),
        "sequence_means": {sequence: means(rows) for sequence, rows in clips.items()},
        "central_frame": means(central),
    }


def score(output):
    frames = []
    for row in records():
        path = Path(row["sequence"], row["frame"])
        prediction = output / "restored" / path
        reference = output / "reference" / path
        frames.append(
            {
                "sequence": row["sequence"],
                "frame": row["frame"],
                **score_frame(prediction, reference),
                "prediction_sha256": file_hash(prediction),
            }
        )
    (output / "frames.jsonl").write_text(
        "".join(json.dumps(frame) + "\n" for frame in frames)
    )
    (output / "metrics.json").write_text(json.dumps(summarize(frames), indent=2) + "\n")


if __name__ == "__main__":
    score(Path("/outputs"))
