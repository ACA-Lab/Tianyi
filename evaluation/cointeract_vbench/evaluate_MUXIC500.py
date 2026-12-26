"""Evaluate the original CoInteract demo on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.cointeract_vbench.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/cointeract/vbench-muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
    }
    prompt = prepare(output, score_only=args.score_only)
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/cointeract/run.sh",
                "--csv",
                "/outputs/demo.csv",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip_MUXIC500",
            "--video",
            "/outputs/000.mp4",
            "--prompt",
            prompt,
            "--expected-frames",
            "16",
            "--device",
            "cpu",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
