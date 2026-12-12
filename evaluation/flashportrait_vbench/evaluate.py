"""Score the FlashPortrait author case 1 on nine VBench dimensions."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
CASE = (
    "https://raw.githubusercontent.com/Francis-Rings/FlashPortrait/"
    "32f01e74d031f9e616a594369931d3712f7de6d9/examples/case-1"
)
PROMPT = "The girl is singing"
FIXTURES = {
    "reference.png": "3b41f3cfaf4f1e61490a2dbe75e6200aa2d3c53f20b3115c243a35282ae0c294",
    "driven_video.mp4": "f931c5f4b867f6606f7caafedaad4e6efeddf4d06f442ace9528a46ae2d8f00e",
}


def prepare(output, env, *, ffmpeg=None):
    for name, expected in FIXTURES.items():
        with urlopen(f"{CASE}/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Author fixture differs from the archive: {name}")
        (output / name).write_bytes(data)

    if ffmpeg is None:
        ffmpeg = [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-py310-ffmpeg44-cpu",
            "ffmpeg",
        ]
    subprocess.run(
        [
            *ffmpeg,
            "-v",
            "error",
            "-y",
            "-i",
            "/outputs/driven_video.mp4",
            "-frames:v",
            "49",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-threads:v",
            "34",
            "-x264-params",
            "lookahead-threads=8",
            "/outputs/driving.mp4",
        ],
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/flashportrait/vbench")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output, env)
        subprocess.run(
            [
                ROOT / "tianyi/models/flashportrait/run.sh",
                "--reference",
                "/outputs/reference.png",
                "--driving",
                "/outputs/driving.mp4",
                "--prompt",
                PROMPT,
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )

    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "48",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env={**env, "GPU_ID": env.get("GPU_ID", "0").split(",")[0]},
        check=True,
    )


if __name__ == "__main__":
    main()
