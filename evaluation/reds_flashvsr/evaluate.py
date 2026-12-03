"""Run FlashVSR Tiny and score the complete 100-frame REDS sequence."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / args.model / "reds").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-flashvsr",
            "python",
            "-m",
            "evaluation.reds_flashvsr.generate",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    command = [
        launcher,
        "a100-cu124-portrait-sr",
        "python",
        "-m",
        "evaluation.reds_flashvsr.score",
    ]
    if config["bicubic_baseline"]:
        command.append("--bicubic")
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
