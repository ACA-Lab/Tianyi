"""Generate and score 900 aligned 4× patches from the DIV2K validation split."""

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
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "div2k_grid_sr"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            config["evaluation_profile"],
            "python",
            "-m",
            "evaluation.div2k_grid_sr.generate",
            "--model",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.div2k_grid_sr.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
