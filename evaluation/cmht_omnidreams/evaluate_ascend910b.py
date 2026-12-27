"""Generate 15 clips from the rendered CMHT windows and score them on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.cmht_omnidreams.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/omnidreams/cmht15-ascend910b")
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    inference = ROOT / "tianyi/platforms/Ascend_910B/omnidreams/run.sh"
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/vbench:/opt/pixart"
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.cmht_omnidreams._score_ascend910b",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
