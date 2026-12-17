"""Score shadow reconstruction and the underexposed input against each clean clip."""

import argparse
import json
import math
import subprocess
from pathlib import Path

import av
import numpy as np
from scipy.ndimage import correlate1d

from evaluation.davis_underexposure.data import prepare_cases
from tianyi.models.comfy_video import comfy_server
from tianyi.models.ltx_video_edit import edit_videos


def decode(path):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if (
            (stream.width, stream.height) != (576, 320)
            or not stream.average_rate
            or abs(stream.average_rate / 24 - 1) > 0.01
        ):
            raise ValueError(f"{path} must contain 576 × 320 frames at 24 fps")
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(raw, np.uint8).reshape(17, 320, 576, 3)


def blur(frame, kernel):
    horizontal = correlate1d(frame, kernel, axis=1, mode="mirror")
    return correlate1d(horizontal, kernel, axis=0, mode="mirror")


def frame_ssim(reference, output, kernel):
    x, y = reference.astype(np.float64), output.astype(np.float64)
    mx, my = blur(x, kernel), blur(y, kernel)
    vx = np.maximum(0, blur(x * x, kernel) - mx * mx)
    vy = np.maximum(0, blur(y * y, kernel) - my * my)
    cov = blur(x * y, kernel) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return np.mean(
        ((2 * mx * my + c1) * (2 * cov + c2))
        / ((mx * mx + my * my + c1) * (vx + vy + c2))
    )


def score_clip(reference, output):
    offsets = np.arange(-5, 6, dtype=np.float64)
    kernel = np.exp(-(offsets**2) / (2 * 1.5**2))
    kernel /= kernel.sum()
    mse = np.mean((reference.astype(np.float64) - output) ** 2)
    return {
        "psnr_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "ssim": float(
            np.mean(
                [
                    frame_ssim(a, b, kernel)
                    for a, b in zip(reference, output, strict=True)
                ]
            )
        ),
    }


def main(*, server=comfy_server):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx23_black_magic"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    model_dir = Path(__file__).resolve().parents[2] / "tianyi/models" / args.model
    cases = prepare_cases(args.output_dir)
    edit_videos(model_dir, cases, server=server)
    rows = []
    for case in cases:
        target = decode(case["target"])
        rows.append(
            {
                "sequence": case["sequence"],
                "seed": case["seed"],
                "input": score_clip(target, decode(case["video"])),
                "generated": score_clip(target, decode(case["output"])),
            }
        )
    means = {
        method: {
            key: float(np.mean([row[method][key] for row in rows]))
            for key in ("psnr_db", "ssim")
        }
        for method in ("input", "generated")
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps({"clips": rows, "macro_mean": means}, indent=2) + "\n"
    )
    print(json.dumps(means))


if __name__ == "__main__":
    main()
