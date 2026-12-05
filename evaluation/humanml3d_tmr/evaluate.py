"""Run the frozen HumanML3D-272 15-caption evaluation or score existing motions."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/motionstreamer"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(destination)}

    def run(profile, module, *options):
        subprocess.run(
            [ROOT / "scripts/run_a100.sh", profile, "python", "-m", module, *options],
            env=env,
            check=True,
        )

    score_module = "evaluation.humanml3d_tmr.score"
    run("a100-cu124-motionstreamer-score", score_module, "--prepare")
    if not args.score_only:
        run(
            "a100-cu124-motionstreamer",
            "tianyi.models.motionstreamer.infer",
            "--requests",
            "/outputs/requests.json",
            "--output-dir",
            "/outputs/generated",
        )
    run("a100-cu124-motionstreamer-score", score_module)


if __name__ == "__main__":
    main()
