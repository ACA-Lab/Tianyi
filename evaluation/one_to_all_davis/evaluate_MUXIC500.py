"""Evaluate One-to-All 1.3B on the frozen DAVIS validation clips."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.one_to_all_davis.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/one_to_all_13b_muxic500")
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/deps:"
            "/opt/tianyi/transformers-4.57"
        ),
    }
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500/one_to_all_13b/run.sh"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.one_to_all_davis._prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.one_to_all_davis._score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
