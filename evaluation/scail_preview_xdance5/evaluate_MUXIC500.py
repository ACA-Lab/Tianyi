"""Generate five SCAIL-Preview clips on MetaX C500 and score them with VBench-I2V."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.scail_preview_xdance5.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/scail_preview/xdance-muxic500",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    runner = ROOT / "scripts/run_muxic500.sh"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    }
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "--cpu",
                "--bash",
                "-c",
                "PATH=/opt/tianyi/ffmpeg44/bin:$PATH exec python3 -B -m evaluation.scail_preview_xdance5.prepare",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/scail_preview/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            runner,
            "--cpu",
            "-m",
            "evaluation.vbench_i2v._score_MUXIC500",
            "--device",
            "cpu",
            "--fixtures",
            "/workspace/evaluation/scail_preview_xdance5/fixtures.json",
            "--expected-frames",
            "65",
            "--metric-name",
            "vbench_i2v_xdance5_proxy_macro_mean_10",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
