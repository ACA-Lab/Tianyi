"""Run the ConsisID single-portrait VBench example on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

from evaluation.consisid_vbench.evaluate import FIXTURE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/consisid_preview/vbench-muxic500"),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    fixture = json.loads(FIXTURE.read_text())
    if not args.score_only:
        with urlopen(fixture["image_url"], timeout=60) as response:
            (output / "reference.png").write_bytes(response.read())
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/consisid_preview/run.sh",
                "--reference",
                "/outputs/reference.png",
                "--prompt",
                fixture["prompt"],
                "--seed",
                str(fixture["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip_MUXIC500",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            fixture["prompt"],
            "--expected-frames",
            "49",
            "--framewise-background",
            "--device",
            "cpu",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
