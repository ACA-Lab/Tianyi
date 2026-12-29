"""Score 81-frame MOVi-A reconstructions against their source clips."""

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

FIXTURES = Path(__file__).with_name("fixtures.json")
SIZE = (640, 352)
FRAME_COUNT = 81


def video_size(path):
    if shutil.which("ffprobe") is None:
        import av

        with av.open(str(path)) as container:
            video = container.streams.video[0]
            return video.width, video.height
    probe = subprocess.check_output(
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
        ],
        text=True,
    )
    stream = json.loads(probe)["streams"][0]
    return stream["width"], stream["height"]


def decode(path):
    width, height = video_size(path)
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
            "-vsync",
            "0",
            "pipe:1",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)


def score_scene(scene, reference_path, generated_path):
    reference = decode(reference_path)
    generated = decode(generated_path)
    expected = (FRAME_COUNT, SIZE[1], SIZE[0], 3)
    if len(reference) != FRAME_COUNT or generated.shape != expected:
        raise ValueError(
            f"Unexpected video shapes for {scene}: {reference.shape} and {generated.shape}"
        )
    rows = []
    for index, (source, output) in enumerate(zip(reference, generated, strict=True)):
        target = np.asarray(
            Image.fromarray(source).resize(SIZE, Image.Resampling.BICUBIC)
        )
        rows.append(
            {
                "scene": scene,
                "frame": index,
                "psnr_rgb_db": float(
                    peak_signal_noise_ratio(target, output, data_range=255)
                ),
                "ssim_rgb": float(
                    structural_similarity(
                        target, output, data_range=255, channel_axis=2
                    )
                ),
            }
        )
    return rows


def summarize(rows, scenes):
    names = {
        "psnr_rgb_db": "macro_mean_scene_psnr_rgb_db",
        "ssim_rgb": "macro_mean_scene_ssim_rgb",
    }
    return {
        "scenes": len(scenes),
        "frames_per_scene": FRAME_COUNT,
        **{
            name: float(
                np.mean(
                    [
                        np.mean([row[metric] for row in rows if row["scene"] == scene])
                        for scene in scenes
                    ]
                )
            )
            for metric, name in names.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = [case["scene"] for case in json.loads(FIXTURES.read_text())["cases"]]
    rows = []
    for scene in scenes:
        rows.extend(
            score_scene(
                scene,
                args.references / scene / "rgb_input_81f.mp4",
                args.generated / f"{scene}.mp4",
            )
        )
    summary = summarize(rows, scenes)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "reconstruction_metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    with (args.output / "per_frame_metrics.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=["scene", "frame", "psnr_rgb_db", "ssim_rgb"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
