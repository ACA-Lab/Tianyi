"""Score DAVIS colorization with RGB PSNR, uniform-window SSIM and CDC."""

import csv
import io
import json
import math
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluation.davis_colorizer.prepare import FRAME_COUNT, frame_paths, windows
from evaluation.davis_video_vae.data import validation_archive


def decoded_frames(path):
    metadata = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "json",
            path,
        ]
    )
    stream = json.loads(metadata)["streams"][0]
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(
        -1, stream["height"], stream["width"], 3
    )


def resize_reference(image, width, height):
    source_width, source_height = image.size
    aspect = width / height
    if source_width / source_height > aspect:
        crop = max(1, round(source_height * aspect))
        left = (source_width - crop) // 2
        image = image.crop((left, 0, left + crop, source_height))
    elif source_width / source_height < aspect:
        crop = max(1, round(source_width / aspect))
        top = (source_height - crop) // 2
        image = image.crop((0, top, source_width, top + crop))
    return np.asarray(image.resize((width, height), Image.Resampling.LANCZOS))


def box_mean(array):
    kernel = 11
    integral = np.pad(array.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    return (
        integral[kernel:, kernel:]
        - integral[:-kernel, kernel:]
        - integral[kernel:, :-kernel]
        + integral[:-kernel, :-kernel]
    ) / kernel**2


def rgb_metrics(prediction, target):
    x, y = prediction.astype(np.float64), target.astype(np.float64)
    mse = float(np.mean((x - y) ** 2))
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    mean_x, mean_y = box_mean(x), box_mean(y)
    var_x = np.maximum(0, box_mean(x * x) - mean_x * mean_x)
    var_y = np.maximum(0, box_mean(y * y) - mean_y * mean_y)
    covariance = box_mean(x * y) - mean_x * mean_y
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = (
        (2 * mean_x * mean_y + c1)
        * (2 * covariance + c2)
        / ((mean_x * mean_x + mean_y * mean_y + c1) * (var_x + var_y + c2))
    )
    return psnr, float(np.mean(ssim))


def kl(p, q):
    keep = p > 0
    return float(np.sum(p[keep] * np.log(p[keep] / q[keep])))


def js(p, q):
    mean = (p + q) / 2
    return 0.5 * kl(p, mean) + 0.5 * kl(q, mean)


def cdc(frames):
    counts = np.array(
        [
            [
                np.bincount(frame[:, :, channel].ravel(), minlength=256)
                for channel in range(3)
            ]
            for frame in frames
        ],
        dtype=np.float64,
    )
    distributions = counts / counts.sum(axis=2, keepdims=True)
    lags = {
        f"cdc_t{lag}": float(
            np.mean(
                [
                    js(p, q)
                    for before, after in zip(
                        distributions[:-lag], distributions[lag:], strict=True
                    )
                    for p, q in zip(before, after, strict=True)
                ]
            )
        )
        for lag in (1, 2, 4)
    }
    return {**lags, "cdc_macro": float(np.mean(list(lags.values())))}


def score_window(archive, path, window, index):
    frames = decoded_frames(path)
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"{path} must contain {FRAME_COUNT} video frames")
    height, width = frames.shape[1:3]
    rows = []
    for frame_index, (frame, member) in enumerate(
        zip(frames, frame_paths(window), strict=True)
    ):
        with Image.open(io.BytesIO(archive.read(member))) as image:
            target = resize_reference(image.convert("RGB"), width, height)
        psnr, ssim = rgb_metrics(frame, target)
        rows.append(
            {
                "sample_index": index,
                "frame_index": frame_index,
                "source_frame": member,
                "psnr_db": psnr,
                "ssim_uniform11": ssim,
            }
        )
    return rows, {"sample_index": index, **cdc(frames)}


def mean(rows, key):
    return float(np.mean([row[key] for row in rows]))


def summarize(frames, samples):
    return {
        "scored_windows": len(samples),
        "scored_frames": len(frames),
        "PSNR_dB_macro_over_frames": mean(frames, "psnr_db"),
        "SSIM_uniform11_macro_over_frames": mean(frames, "ssim_uniform11"),
        "CDC_macro_over_windows": mean(samples, "cdc_macro"),
        **{f"CDC_t{lag}": mean(samples, f"cdc_t{lag}") for lag in (1, 2, 4)},
    }


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score(output):
    frames, samples = [], []
    with ZipFile(validation_archive()) as archive:
        for index, window in enumerate(windows()):
            prediction = output / "predictions" / f"sample_{index:03d}.mp4"
            scores, sample = score_window(archive, prediction, window, index)
            frames.extend(scores)
            samples.append(sample)
    write_csv(output / "per_frame.csv", frames)
    write_csv(output / "per_window.csv", samples)
    (output / "metrics.json").write_text(
        json.dumps(summarize(frames, samples), indent=2) + "\n"
    )


if __name__ == "__main__":
    score(Path("/outputs"))
