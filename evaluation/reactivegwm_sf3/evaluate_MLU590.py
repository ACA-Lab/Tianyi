"""Generate the six SF3 examples and score DINO subject consistency on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("reactivegwm_sf3",))
    args = parser.parse_args()

    output = ROOT / "outputs" / args.model / "sf3-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vbench-i2v-legacy-resize",
            "-m",
            "evaluation.reactivegwm_sf3._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
