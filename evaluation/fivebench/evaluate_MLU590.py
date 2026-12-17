"""Edit and score the 100 FiVE-Bench clips on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lucy_edit_dev"], required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/MLU_590/lucy_edit_dev/fivebench",
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    for stage in ("generate", "score"):
        if stage == "generate" and args.score_only:
            continue
        profile = "--lucy-edit" if stage == "generate" else "--fivebench"
        subprocess.run(
            [
                ROOT / "scripts/run_mlu590.sh",
                profile,
                "-m",
                "evaluation.fivebench.run_MLU590",
                stage,
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
