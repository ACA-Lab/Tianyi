"""Score Sobel edge alignment with a two-pixel tolerance."""

import argparse
import json
import subprocess
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 576, 320
FRAME_COUNT = 33
METRIC = "depth_boundary_edge_f1_tolerance2px_33f_proxy"


def decode_video(video):
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate",
            "-of",
            "json",
            video,
        ],
        text=True,
    )
    stream = json.loads(probe)["streams"][0]
    if (stream["width"], stream["height"], stream["r_frame_rate"]) != (
        WIDTH,
        HEIGHT,
        "24/1",
    ):
        raise ValueError(f"Expected a {WIDTH}x{HEIGHT} video at 24 fps")
    pixels = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            video,
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    )
    frames = np.frombuffer(pixels, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} video frames, got {len(frames)}")
    return frames


def sobel_edges(gray):
    p = np.pad(gray, 1, mode="reflect")
    gx = (
        p[:-2, 2:]
        + 2 * p[1:-1, 2:]
        + p[2:, 2:]
        - p[:-2, :-2]
        - 2 * p[1:-1, :-2]
        - p[2:, :-2]
    ) / 8
    gy = (
        p[2:, :-2]
        + 2 * p[2:, 1:-1]
        + p[2:, 2:]
        - p[:-2, :-2]
        - 2 * p[:-2, 1:-1]
        - p[:-2, 2:]
    ) / 8
    return np.sqrt(gx * gx + gy * gy) >= 0.08


def dilate_edges(edges):
    padded = np.pad(edges, 2)
    height, width = edges.shape
    return np.logical_or.reduce(
        [padded[y : y + height, x : x + width] for y, x in product(range(5), repeat=2)]
    )


def f1(precision, recall):
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score(frames, guides):
    per_frame = []
    matched_predicted = predicted_total = matched_reference = reference_total = 0
    for index, frame in enumerate(frames):
        rgb = frame.astype(np.float32) / 255.0
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        path = guides / f"guide_{index:03d}.png"
        with Image.open(path) as image:
            guide = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
        predicted = sobel_edges(gray)
        reference = sobel_edges(guide)
        predicted_count, reference_count = int(predicted.sum()), int(reference.sum())
        if not predicted_count or not reference_count:
            raise ValueError(f"Frame {index} has an empty edge map")

        predicted_hits = int((predicted & dilate_edges(reference)).sum())
        reference_hits = int((reference & dilate_edges(predicted)).sum())
        precision = predicted_hits / predicted_count
        recall = reference_hits / reference_count
        matched_predicted += predicted_hits
        matched_reference += reference_hits
        predicted_total += predicted_count
        reference_total += reference_count
        per_frame.append(
            {
                "position": index,
                "guide": path.name,
                "predicted_edge_pixels": predicted_count,
                "guide_edge_pixels": reference_count,
                "precision_2px": precision,
                "recall_2px": recall,
                "f1_2px": f1(precision, recall),
            }
        )
    precision = matched_predicted / predicted_total
    recall = matched_reference / reference_total
    return {
        "metric": METRIC,
        "value": f1(precision, recall),
        "pooled_precision": precision,
        "pooled_recall": recall,
        "mean_frame_f1": float(np.mean([frame["f1_2px"] for frame in per_frame])),
        "per_frame": per_frame,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("guides", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = score(decode_video(args.video), args.guides)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{METRIC} = {result['value']:.10f}")


if __name__ == "__main__":
    main()
