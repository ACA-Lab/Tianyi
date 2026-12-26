"""Evaluate ArcFace identity similarity across 15 HunyuanPortrait clips."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from torch.hub import download_url_to_file

AUTHOR_ASSETS = (
    "https://raw.githubusercontent.com/Tencent-Hunyuan/HunyuanPortrait/"
    "48bae74f79b1ab84e84e95a0ca99d0b176781a80/assets"
)
FIXTURES = {
    "source_image.png": "37f5d8942feba782fcdeae9637f18a9cff0b4bab5cdf24470dd46d485b8a7c37",
    "driving_video.mp4": "1a4af4ee43cca5ce3012f31ce141544e96a945496dc3f3cb6e835330328dedca",
}
SOURCE_FRAMES = (8, 17, 25, 34, 42, 51, 59, 68, 76, 85, 93, 102, 110, 119)


def prepare(work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    for name, sha256 in FIXTURES.items():
        path = work_dir / name
        if not path.is_file():
            download_url_to_file(f"{AUTHOR_ASSETS}/{name}", str(path), sha256)
    driver = work_dir / "driving_video.mp4"
    for frame in SOURCE_FRAMES:
        path = work_dir / f"frame_{frame:03d}.png"
        if not path.is_file():
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    str(driver),
                    "-vf",
                    f"select=eq(n\\,{frame})",
                    "-vsync",
                    "0",
                    "-frames:v",
                    "1",
                    str(path),
                ],
                check=True,
            )


def main(*, inference_module="tianyi.models.hunyuan_portrait.infer"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    work = args.work_dir
    driver = work / "driving_video.mp4"
    images = [
        work / "source_image.png",
        *(work / f"frame_{i:03d}.png" for i in SOURCE_FRAMES),
    ]
    cases = [(image, work / f"case_{i:03d}", 42 + i) for i, image in enumerate(images)]

    if not args.score_only:
        prepare(work)
        for image, directory, seed in cases:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    inference_module,
                    "--image",
                    str(image),
                    "--driver",
                    str(driver),
                    "--output",
                    str(directory),
                    "--seed",
                    str(seed),
                ],
                check=True,
            )

    from evaluation.hunyuan_portrait_identity.score import score

    metrics = score(cases)
    (work / "identity_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["precision_value"])


if __name__ == "__main__":
    main()
