"""Score restored DAVIS clips and their Lanczos baselines against the clean frames."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from evaluation.davis_pixel_upscaler.prepare import NFRAMES, PADDING, SIZES, WINDOWS

PRIMARY = (0, 49, 99)


def decoded_rgb(path, size):
    width, height = size
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-frames:v",
            str(NFRAMES),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(NFRAMES, height, width, 3)


def rgb_scores(frames, references):
    psnr, ssim = [], []
    for frame, reference in zip(frames, references, strict=True):
        difference = frame.astype(np.float32) - reference.astype(np.float32)
        mse = float(np.mean(difference**2))
        psnr.append(10 * math.log10(255**2 / mse) if mse else math.inf)
        ssim.append(
            structural_similarity(
                frame,
                reference,
                channel_axis=2,
                data_range=255,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
        )
    return {"psnr_db": float(np.mean(psnr)), "ssim": float(np.mean(ssim))}


def score_clip(path, scale):
    source_size, output_size = SIZES[scale]
    target = decoded_rgb(path / "target.mkv", (576, 320))
    restored = decoded_rgb(path / f"output_x{scale}.mp4", output_size)
    guide = decoded_rgb(path / f"input_x{scale}.mp4", source_size)
    lanczos = np.stack(
        [
            np.asarray(
                Image.fromarray(frame).resize(output_size, Image.Resampling.LANCZOS)
            )
            for frame in guide
        ]
    )
    if scale == 4:
        restored = restored[:, PADDING:-PADDING, PADDING:-PADDING]
        lanczos = lanczos[:, PADDING:-PADDING, PADDING:-PADDING]
    return {
        "restored": rgb_scores(restored, target),
        "lanczos": rgb_scores(lanczos, target),
    }


def score(output):
    results = {}
    for scale in SIZES:
        clips = {pos: score_clip(output / f"{pos:03d}", scale) for pos, _, _ in WINDOWS}
        aggregate = {
            method: {
                metric: float(np.mean([clips[pos][method][metric] for pos in PRIMARY]))
                for metric in ("psnr_db", "ssim")
            }
            for method in ("restored", "lanczos")
        }
        results[f"x{scale}"] = {
            "primary_positions": PRIMARY,
            "macro_mean": aggregate,
            "per_clip": clips,
        }
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    score(Path("/outputs"))
