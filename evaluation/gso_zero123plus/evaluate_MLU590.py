"""Generate and score the six-view GSO100 grids on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "zero123plus_v11"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / MODEL / "gso100-mlu590").resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_mlu590.sh"
    for command in (
        [launcher, "--zero123plus", "-m", "evaluation.gso_zero123plus.prepare"],
        [
            ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        [
            launcher,
            "--pool3-fid",
            "-c",
            "from pathlib import Path; from evaluation.gso_zero123plus.score import score; score(Path('/outputs'), device='mlu:0')",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
