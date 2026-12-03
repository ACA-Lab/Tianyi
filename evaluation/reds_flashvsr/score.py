"""Score the decoded MP4 frames against the center-cropped REDS references."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from evaluation.reds_flashvsr.protocol import WINDOWS, video_name
from evaluation.reds_seedvr.data import frame_paths


def scores(frame, target):
    mse = np.mean((frame.astype(np.float64) - target.astype(np.float64)) ** 2)
    psnr = float(10 * np.log10(255**2 / mse)) if mse else float("inf")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    reference = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
    return {
        "psnr_db": psnr,
        "ssim": float(structural_similarity(gray, reference, data_range=255)),
    }


def averages(rows):
    return {
        key: float(np.mean([row[key] for row in rows])) for key in ("psnr_db", "ssim")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--bicubic", action="store_true")
    args = parser.parse_args()
    references = frame_paths("reference")
    inputs = frame_paths("input") if args.bicubic else []
    rows, baseline = [], []
    for start, _, first in WINDOWS:
        video = cv2.VideoCapture(str(args.output_dir / video_name(start)))
        try:
            for i in range(37):
                ok, frame = video.read()
                if not ok:
                    raise ValueError(
                        f"Could not decode frame {i} of {video_name(start)}"
                    )
                if i < first:
                    continue
                position = start + i
                target = cv2.imread(str(references[position]))[40:680]
                rows.append(
                    {
                        "frame": position,
                        "window_start": start,
                        "output_index": i,
                        **scores(frame, target),
                    }
                )
                if args.bicubic:
                    low = cv2.imread(str(inputs[position]))
                    up = cv2.resize(low, (1280, 720), interpolation=cv2.INTER_CUBIC)
                    baseline.append(scores(up[40:680], target))
        finally:
            video.release()
    result = {"frames": len(rows), "mean": averages(rows), "per_frame": rows}
    if baseline:
        result["bicubic_mean"] = averages(baseline)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["mean"]))


if __name__ == "__main__":
    main()
