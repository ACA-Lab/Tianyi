"""Compare decoded SparseCtrl video frames with their paired DAVIS frames."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from evaluation.davis_scribble.data import KEYFRAMES, SIZE, cases


def block_ssim(a, b):
    def blocks(image):
        height, width, channels = image.shape
        return image.reshape(height // 8, 8, width // 8, 8, channels).astype(np.float64)

    a, b = blocks(a), blocks(b)
    axes = (1, 3)
    ma, mb = a.mean(axis=axes), b.mean(axis=axes)
    da, db = a - ma[:, None, :, None], b - mb[:, None, :, None]
    va, vb = (da**2).mean(axis=axes), (db**2).mean(axis=axes)
    cov = (da * db).mean(axis=axes)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(
        (
            ((2 * ma * mb + c1) * (2 * cov + c2))
            / ((ma**2 + mb**2 + c1) * (va + vb + c2))
        ).mean()
    )


def psnr(mse):
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def score_clip(path, refs, *, ffmpeg="ffmpeg"):
    raw = subprocess.check_output(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(16, SIZE[1], SIZE[0], 3)
    errors, similarities, baseline_errors, baseline_similarities = [], [], [], []
    for j, (frame, ref) in enumerate(zip(frames, refs)):
        left, right = (0, 8) if j <= 8 else (8, 15)
        t = (j - left) / (right - left)
        blend = (
            np.rint(
                (1 - t) * refs[left].astype(np.float32)
                + t * refs[right].astype(np.float32)
            )
            .clip(0, 255)
            .astype(np.uint8)
        )
        errors.append(np.mean((frame.astype(np.float64) - ref) ** 2))
        baseline_errors.append(np.mean((blend.astype(np.float64) - ref) ** 2))
        similarities.append(block_ssim(frame, ref))
        baseline_similarities.append(block_ssim(blend, ref))
    return {
        "psnr_db": psnr(np.mean(errors)),
        "ssim_8x8": float(np.mean(similarities)),
        "keyframe_psnr_db": {str(j): psnr(errors[j]) for j in KEYFRAMES},
        "interpolation_psnr_db": psnr(np.mean(baseline_errors)),
        "interpolation_ssim_8x8": float(np.mean(baseline_similarities)),
    }


def main(device="cuda", *, generator_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=["animatediff_sparsectrl_scribble"], required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        from tianyi.models.animatediff_sparsectrl_scribble.infer import (
            animate,
            load_pipeline,
        )

        pipe, config = load_pipeline(device)
    rows = []
    for i, (seq, prompt, refs, scribbles) in enumerate(cases()):
        output = args.output_dir / f"{i:02d}-{seq}.mp4"
        if not args.score_only:
            animate(
                pipe,
                config,
                scribbles,
                prompt,
                42 + i,
                output,
                generator_device or device,
            )
        rows.append(
            {
                "sequence": seq,
                "seed": 42 + i,
                **score_clip(output, refs, ffmpeg=args.ffmpeg),
            }
        )
    scores = {
        name: float(np.mean([r[name] for r in rows]))
        for name in (
            "psnr_db",
            "ssim_8x8",
            "interpolation_psnr_db",
            "interpolation_ssim_8x8",
        )
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"samples": rows, **scores}, indent=2) + "\n"
    )
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
