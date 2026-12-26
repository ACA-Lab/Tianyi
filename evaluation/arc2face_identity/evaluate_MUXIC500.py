"""Measure identity similarity on 48 Arc2Face portraits generated on C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.arc2face_identity.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/arc2face-identity-muxic500"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/arc2face:/opt/tianyi/arc2face/deps:"
        "/opt/tianyi/insightface:/opt/tianyi/hairfastgan/deps"
    )
    launcher = ROOT / "scripts/run_muxic500.sh"
    runner = ROOT / "tianyi/platforms/MUXI_C500/arc2face/run.sh"
    for command in (
        [launcher, "--cpu", "-m", "evaluation.arc2face_identity._dataset"],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [launcher, "-m", "evaluation.arc2face_identity._score"],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
