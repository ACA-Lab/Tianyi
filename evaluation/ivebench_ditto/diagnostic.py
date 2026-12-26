"""Measure adjacent-frame stability on three IVEBench Short clips."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub import hf_hub_download

FIXTURES = Path(__file__).with_name("fixtures.json")
FFMPEG = "/opt/tianyi/ffmpeg44/bin/ffmpeg"
FRAMES, HEIGHT, WIDTH = 73, 480, 832


def normalize(source, target, source_frames, threads):
    indices = [round(i * (source_frames - 1) / (FRAMES - 1)) for i in range(FRAMES)]
    select = "+".join(f"eq(n\\,{index})" for index in indices)
    filters = (
        f"select='{select}',scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH}:{HEIGHT},setsar=1"
    )
    subprocess.run(
        [
            FFMPEG,
            "-v",
            "error",
            "-y",
            "-i",
            source,
            "-an",
            "-vf",
            filters,
            "-vsync",
            "0",
            "-frames:v",
            str(FRAMES),
            "-threads",
            str(threads),
            "-filter_threads",
            "1",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            target,
        ],
        check=True,
    )


def temporal_flickering(path):
    decoded = subprocess.check_output(
        [
            FFMPEG,
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ]
    )
    frames = np.frombuffer(decoded, dtype=np.uint8).reshape(FRAMES, HEIGHT, WIDTH, 3)
    differences = [
        float(np.abs(before.astype(np.float32) - after.astype(np.float32)).mean())
        for before, after in zip(frames[:-1], frames[1:], strict=True)
    ]
    return float(np.clip((255 - sum(differences) / len(differences)) / 255, 0, 1))


def main():
    from tianyi.platforms.MLU_590.ditto.infer import edit_videos

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/outputs/ditto-ivebench"))
    output = parser.parse_args().output
    fixtures = json.loads(FIXTURES.read_text())
    output.mkdir(parents=True, exist_ok=True)
    requests = []
    with TemporaryDirectory(prefix="ditto-ivebench-") as directory:
        for item in fixtures["samples"]:
            source = Path(
                hf_hub_download(
                    fixtures["repo_id"],
                    item["filename"],
                    revision=fixtures["revision"],
                    repo_type="dataset",
                )
            )
            if hashlib.sha256(source.read_bytes()).hexdigest() != item["source_sha256"]:
                raise ValueError(f"Unexpected source clip: {source.name}")
            normalized = Path(directory) / source.name
            normalize(
                source, normalized, item["source_frames"], item["encoder_threads"]
            )
            if (
                hashlib.sha256(normalized.read_bytes()).hexdigest()
                != item["normalized_sha256"]
            ):
                raise ValueError(
                    f"Preprocessed clip differs from archive: {source.name}"
                )
            requests.append(
                {
                    "video": str(normalized),
                    "prompt": item["prompt"],
                    "seed": item["seed"],
                    "output": output / source.name,
                }
            )
        edit_videos(requests)
    scores = {
        request["output"].name: temporal_flickering(request["output"])
        for request in requests
    }
    summary = {
        "temporal_flickering_diagnostic_mean": sum(scores.values()) / len(scores),
        "per_video": scores,
    }
    text = json.dumps(summary, indent=2) + "\n"
    (output / "metrics.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
