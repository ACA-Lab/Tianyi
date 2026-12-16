"""Evaluate OnlyFlow motion transfer on ten VACE clips with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def score():
    from evaluation.onlyflow_vace import protocol
    from tianyi.platforms.MUXI_C500.onlyflow.infer import motion_inputs

    with motion_inputs(protocol):
        protocol.score()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/onlyflow_vace_muxic500")
    )
    parser.add_argument(
        "--score-in-container", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.score_in_container:
        score()
        return

    runner = ROOT / "scripts/run_muxic500.sh"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/onlyflow",
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
    }
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.onlyflow_vace.protocol", "prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/onlyflow/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            runner,
            "-m",
            "evaluation.onlyflow_vace.evaluate_MUXIC500",
            "--score-in-container",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
