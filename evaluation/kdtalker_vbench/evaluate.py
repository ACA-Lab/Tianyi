"""Score KDTalker on the published Ben Cardin portrait and audio example."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
DATA = (
    "https://raw.githubusercontent.com/chaolongy/KDTalker/"
    "f78bf4c9c48d5ee639f45249be86977f7ef5a8dd/example"
)
FIXTURES = (
    (
        "source_image/WDA_BenCardin1_000.png",
        "portrait.png",
        "bfce30c119f762955b7b3fb5ac21053c51d01a50b33838d384aa5a16c0077ea5",
    ),
    (
        "audio_driven/WDA_BenCardin1_000.wav",
        "driving.wav",
        "46cba9e5aa26d94ce13ff5eeef3e40e8086337e07f6c3d553497ea1b9f8a5e23",
    ),
)
PROMPT = (
    "Audio-driven talking-head video of a man speaking, generated from "
    "the author demo portrait and driving audio."
)


def prepare(output):
    for source, name, sha256 in FIXTURES:
        with urlopen(f"{DATA}/{source}", timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != sha256:
            raise ValueError(f"Author fixture differs from the archive: {source}")
        (output / name).write_bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kdtalker/vbench")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output)
        subprocess.run(
            [
                ROOT / "tianyi/models/kdtalker/run.sh",
                "--portrait",
                "/outputs/portrait.png",
                "--audio",
                "/outputs/driving.wav",
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench-cpu",
            "python",
            "-m",
            "evaluation.vbench_t2v.score_clip",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "200",
            "--device",
            "cpu",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
