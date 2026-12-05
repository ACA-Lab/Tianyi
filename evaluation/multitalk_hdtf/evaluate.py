"""Reproduce the one-pair HDTF MultiTalk evaluation."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).with_name("fixture.json")
MODULE = "evaluation.multitalk_hdtf.evaluate"
VIDEO = "multitalk.mp4"


def prepare(output, fixture):
    import requests

    from evaluation.zip_members import download_member

    with requests.Session() as session:
        video = download_member(
            session, fixture["url"], fixture["clip"], fixture["member"], output
        )
    for flags, file in (
        (["-frames:v", "1"], "reference.png"),
        (["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"], "condition.wav"),
    ):
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                video,
                *flags,
                output / file,
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/multitalk_hdtf"
    )
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(FIXTURE.read_text())
    if args.prepare_only:
        prepare(output, fixture)
        return
    launch = ROOT / "scripts/run_a100.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    for command in (
        [
            launch,
            "a100-cu124-py310-cpu",
            "python",
            "-m",
            MODULE,
            "--prepare-only",
            "--output-dir",
            "/outputs",
        ],
        [
            ROOT / "tianyi/models/meigen_multitalk/run.sh",
            "--image",
            "/outputs/reference.png",
            "--audio",
            "/outputs/condition.wav",
            "--prompt",
            fixture["prompt"],
            "--seed",
            str(fixture["seed"]),
            "--output",
            f"/outputs/{VIDEO}",
        ],
        [
            launch,
            "a100-cu124-syncnet",
            "python",
            "-m",
            "evaluation.multitalk_hdtf.score",
            "--video",
            f"/outputs/{VIDEO}",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
