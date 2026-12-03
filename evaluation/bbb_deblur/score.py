"""Compare the deblur output and its blurred guide with the aligned clean sequence."""

import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from evaluation.bbb_deblur.prepare import CLIP_LENGTH, cases
from evaluation.davis_video_restoration.data import ffmpeg


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32)


def psnr(reference, prediction):
    mse = float(np.mean((reference - prediction) ** 2))
    return float(10 * np.log10(255**2 / mse)) if mse else float("inf")


def ssim(reference, prediction):
    process = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-framerate",
            "24",
            "-start_number",
            "0",
            "-i",
            reference / "%03d.png",
            "-framerate",
            "24",
            "-start_number",
            "0",
            "-i",
            prediction / "%03d.png",
            "-frames:v",
            str(CLIP_LENGTH),
            "-lavfi",
            "ssim",
            "-f",
            "null",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(re.findall(r"SSIM .*?All:([0-9.]+)", process.stderr)[-1])


def score_sequence(reference, prediction):
    frames = [f"{index:03d}.png" for index in range(CLIP_LENGTH)]
    if sorted(path.name for path in prediction.glob("*.png")) != frames:
        raise ValueError(f"{prediction} must contain the {CLIP_LENGTH} aligned frames")
    psnr_values = [
        psnr(load_rgb(reference / frame), load_rgb(prediction / frame))
        for frame in frames
    ]
    return {"psnr_db": float(np.mean(psnr_values)), "ssim": ssim(reference, prediction)}


def score_clip(clip):
    with TemporaryDirectory(prefix="bbb-deblur-") as directory:
        frames = Path(directory)
        ffmpeg(
            "-i",
            clip / "restored.mp4",
            "-vsync",
            0,
            "-start_number",
            0,
            frames / "%03d.png",
        )
        restored = score_sequence(clip / "reference", frames)
    guide = score_sequence(clip / "reference", clip / "guide")
    return {"clip": clip.name, "restored": restored, "guide": guide}


def summarize(rows):
    return {
        method: {
            metric: float(np.mean([row[method][metric] for row in rows]))
            for metric in ("psnr_db", "ssim")
        }
        for method in ("restored", "guide")
    }


def score(output):
    rows = [score_clip(output / row["clip"]) for row in cases()]
    (output / "metrics.json").write_text(
        json.dumps({"clips": rows, "macro_mean": summarize(rows)}, indent=2) + "\n"
    )


if __name__ == "__main__":
    score(Path("/outputs"))
