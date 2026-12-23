"""Generate and score the archived ConsisID-preview reference example."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).with_name("fixture.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/consisid_preview/vbench")
    )
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--model", choices=["consisid_preview"], required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(FIXTURE.read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        with urlopen(fixture["image_url"], timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != fixture["image_sha256"]:
            raise ValueError("The reference image differs from the archived fixture")
        (output / "reference.png").write_bytes(content)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
                "--reference",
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
            ROOT / "scripts/run_mlu590.sh",
            "--vbench-t2v",
            "-m",
            "evaluation.vbench_t2v.score_clip_MLU590",
            "--device",
            "mlu:0",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            fixture["prompt"],
            "--expected-frames",
            "49",
            "--framewise-background",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
