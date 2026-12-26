"""Run TemporalNetXL and score target-caption alignment on MetaX C500."""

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
    output = args.output_dir or ROOT / "outputs" / args.model / "loveu-tgve15-muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.57:/opt/tianyi/imgedit-judge",
    }
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.loveu_tgve._benchmark", "prepare"],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [runner, "-m", "evaluation.loveu_tgve._score_MUXIC500"], env=env, check=True
    )


if __name__ == "__main__":
    main()
