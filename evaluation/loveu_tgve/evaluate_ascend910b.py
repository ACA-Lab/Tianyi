"""Run TemporalNetXL and score target-caption alignment on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.loveu_tgve.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="temporalnet_xl", choices=["temporalnet_xl"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "loveu-tgve15-ascend910b"
    )
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/flux:/opt/sd1:/opt/wan",
    }
    runner = ROOT / "scripts/run_ascend910b.sh"
    launcher = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    subprocess.run(
        ["bash", runner, "-m", "evaluation.loveu_tgve._benchmark", "prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        ["bash", runner, "-m", "evaluation.loveu_tgve._score_ascend910b"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
