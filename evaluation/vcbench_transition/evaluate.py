"""Measure paired RGB change on five frozen VC-Bench video windows."""

import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from tianyi.models.ltx23_mergegreen.frames import FRAME_COUNT, MASK, select_frames
from tianyi.models.video_frames import decode_frames, video_stream

SAMPLES = Path(__file__).with_name("samples.json")
WIDTH, HEIGHT = 160, 90
TRANSITIONS = slice(MASK.start - 1, MASK.stop)
MODEL = "tianyi.models.ltx23_mergegreen.infer"


def download(sample, source):
    if not source.is_file():
        from torch.hub import download_url_to_file

        source.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(
            sample["source"], str(source), hash_prefix=sample["sha256"]
        )


def score_video(source, generated, indices):
    stream = video_stream(generated)
    if (
        Fraction(stream["r_frame_rate"]) != 24
        or abs(Fraction(stream["avg_frame_rate"]) - 24) / 24 >= 0.01
        or (stream["width"], stream["height"]) != (576, 320)
    ):
        raise ValueError(f"Expected a 576x320 video at 24 fps: {generated}")

    decoded = list(
        decode_frames(
            generated, WIDTH, HEIGHT, f"scale={WIDTH}:{HEIGHT}:flags=bilinear"
        )
    )
    if len(decoded) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} generated frames: {generated}")

    reference = {
        index: np.asarray(
            Image.fromarray(frame).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        )
        for index, frame in select_frames(source, indices)
    }
    expected = np.asarray([reference[i] for i in indices], dtype=np.float32) / 255.0
    actual = np.asarray(decoded, dtype=np.float32) / 255.0
    ref_delta = np.diff(expected, axis=0)[TRANSITIONS]
    generated_delta = np.diff(actual, axis=0)[TRANSITIONS]
    error = np.abs(generated_delta - ref_delta).mean(axis=(1, 2, 3), dtype=np.float64)

    generated_maps = generated_delta.reshape(len(error), -1).astype(np.float64)
    reference_maps = ref_delta.reshape(len(error), -1).astype(np.float64)
    generated_magnitude = np.abs(generated_maps).mean(axis=1)
    ref_magnitude = np.abs(reference_maps).mean(axis=1)
    generated_maps -= generated_maps.mean(axis=1, keepdims=True)
    reference_maps -= reference_maps.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(generated_maps, axis=1) * np.linalg.norm(
        reference_maps, axis=1
    )
    cosine = np.divide(
        (generated_maps * reference_maps).sum(axis=1),
        norm,
        out=(norm == 0).astype(np.float64),
        where=norm > 1e-12,
    )
    ratios = np.divide(
        generated_magnitude,
        ref_magnitude,
        out=np.where(generated_magnitude <= 1e-9, 1.0, np.inf),
        where=ref_magnitude > 1e-9,
    )
    return {
        "temporal_change_rgb_mae": float(error.mean()),
        "delta_map_cosine": float(cosine.mean()),
        "delta_magnitude_ratio": float(ratios[np.isfinite(ratios)].mean()),
        "left_seam_mae": float(error[0]),
        "right_seam_mae": float(error[-1]),
        "transition_mae": error.tolist(),
    }


def main(model=MODEL):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/ltx23_mergegreen"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    samples = json.loads(SAMPLES.read_text())
    requests = []
    for sample in samples:
        source = args.output / "source" / f"{sample['id']}.mp4"
        download(sample, source)
        requests.append(
            {
                "video": str(source),
                "output": str(args.output / sample["id"] / "generated.mp4"),
                "frames": sample["frames"],
                "prompt": sample["prompt"],
                "seed": sample["seed"],
            }
        )

    if not args.score_only:
        request_file = args.output / "requests.jsonl"
        request_file.write_text(
            "".join(json.dumps(request) + "\n" for request in requests)
        )
        subprocess.run(
            [sys.executable, "-m", model, "--requests", request_file], check=True
        )

    scores = []
    for sample, request in zip(samples, requests, strict=True):
        scores.append(
            {
                "sample_id": sample["id"],
                **score_video(request["video"], request["output"], request["frames"]),
            }
        )
    metrics = (
        "temporal_change_rgb_mae",
        "delta_map_cosine",
        "delta_magnitude_ratio",
        "left_seam_mae",
        "right_seam_mae",
    )
    result = {
        metric: float(np.mean([score[metric] for score in scores]))
        for metric in metrics
    }
    result["samples"] = scores
    (args.output / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["temporal_change_rgb_mae"])


if __name__ == "__main__":
    main()
