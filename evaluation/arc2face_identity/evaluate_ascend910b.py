"""Evaluate Arc2Face on 48 Commons portraits with Ascend 910B generation."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.arc2face_identity.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/arc2face-identity-ascend910b")
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/arc2face:/opt/insightface:/opt/wan:/opt/sd15",
    }
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    runner = ROOT / "tianyi/platforms/Ascend_910B/arc2face/run.sh"
    for command in (
        [*launcher, "evaluation.arc2face_identity._dataset"],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [*launcher, "evaluation.arc2face_identity._score_ascend910b"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
