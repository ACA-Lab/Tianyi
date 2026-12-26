"""Evaluate the archived Face ID portrait on MetaX C500."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx_best_face_id_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        with urlopen(fixture["image_url"], timeout=60) as response:
            portrait = response.read()
        if hashlib.sha256(portrait).hexdigest() != fixture["image_sha256"]:
            raise ValueError("The publisher portrait differs from the archived fixture")
        (output / "reference.png").write_bytes(portrait)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/ltx_best_face_id/run.sh",
                "--image",
                "/outputs/reference.png",
                "--prompt",
                fixture["prompt"],
                "--seed",
                str(fixture["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip_MUXIC500",
            "--device",
            "cpu",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            fixture["prompt"],
            "--expected-frames",
            str(fixture["frames"]),
            "--framewise-background",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
        },
    )


if __name__ == "__main__":
    main()
