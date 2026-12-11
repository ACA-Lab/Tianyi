"""Predict and score the frozen VIGOR Seattle tile on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_RUN = ROOT / "tianyi/platforms/MUXI_C500/sat3dgen/run.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/sat3dgen_dsm"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    cpu_env = {
        **env,
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/sat3dgen:/opt/tianyi/sat3dgen/deps:/opt/tianyi/humo/deps"
        ),
    }
    subprocess.run([*cpu, "evaluation.sat3dgen_dsm.fixture"], env=cpu_env, check=True)
    if not args.score_only:
        subprocess.run(
            [
                MODEL_RUN,
                "--image",
                "/outputs/fixture/satellite.png",
                "--output-dir",
                "/outputs/generated",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.sat3dgen_dsm.score"], env=cpu_env, check=True)


if __name__ == "__main__":
    main()
