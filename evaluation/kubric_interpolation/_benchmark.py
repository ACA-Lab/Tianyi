"""Prepare endpoint pairs and grade the interior RGB frames."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

OUTPUT = Path("/outputs")


def decode(video, directory, count):
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video),
            "-vsync",
            "0",
            str(directory / "%03d.png"),
        ],
        check=True,
    )
    frames = sorted(directory.glob("*.png"))
    if len(frames) != count:
        raise ValueError(f"{video} decoded to {len(frames)} frames, expected {count}")
    return frames


def prepare(config):
    requests = []
    for sample in config["samples"]:
        video = Path(
            hf_hub_download(
                repo_id=config["dataset"],
                revision=config["revision"],
                filename=sample["filename"],
                repo_type="dataset",
            )
        )
        if hashlib.sha256(video.read_bytes()).hexdigest() != sample["sha256"]:
            raise ValueError(f"Source clip checksum changed for {sample['sample_id']}")
        sample_id = sample["sample_id"]
        frames = decode(video, OUTPUT / "reference" / sample_id, 18)
        requests.append(
            {
                "start": str(frames[0]),
                "end": str(frames[-1]),
                "seed": sample["seed"],
                "output": str(OUTPUT / "videos" / f"{sample_id}.mp4"),
            }
        )
    (OUTPUT / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def frame_score(prediction, reference):
    with Image.open(prediction) as actual, Image.open(reference) as expected:
        expected = expected.convert("RGB")
        actual = actual.convert("RGB")
        if actual.size != expected.size:
            actual = actual.resize(expected.size, Image.Resampling.LANCZOS)
        delta = np.asarray(actual, dtype=np.float32) - np.asarray(
            expected, dtype=np.float32
        )
    mse = float(np.mean(delta**2))
    return 10 * math.log10(255**2 / mse) if mse else math.inf


def json_score(value):
    return value if math.isfinite(value) else None


def score(config):
    results = []
    interior = []
    including_endpoints = []
    for sample in config["samples"]:
        sample_id = sample["sample_id"]
        video = OUTPUT / "videos" / f"{sample_id}.mp4"
        reference = sorted((OUTPUT / "reference" / sample_id).glob("*.png"))
        if len(reference) != 18:
            raise ValueError(f"{sample_id} requires all 18 reference frames")
        positions = [round(i * 80 / 17) for i in range(18)]
        with TemporaryDirectory() as path:
            generated = decode(video, Path(path), 81)
            psnr = [
                frame_score(generated[i], target)
                for i, target in zip(positions, reference)
            ]
        result = mean(psnr[1:-1])
        interior.append(result)
        including_endpoints.append(mean(psnr))
        results.append(
            {
                "sample_id": sample_id,
                "seed": sample["seed"],
                "generated_frame_indices": positions,
                "frame_psnr_db": [json_score(value) for value in psnr],
                "psnr_interior_mean_db": json_score(result),
            }
        )
    metrics = {
        "clips": len(results),
        "scored_interior_frames": len(results) * 16,
        "psnr_interior_mean_db": json_score(mean(interior)),
        "psnr_all18_mean_db": json_score(mean(including_endpoints)),
        "per_clip": results,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    config = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    {"prepare": prepare, "score": score}[parser.parse_args().stage](config)
