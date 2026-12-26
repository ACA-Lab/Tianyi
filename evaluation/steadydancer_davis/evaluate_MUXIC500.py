"""Run SteadyDancer on the three DAVIS-2017 pose-control clips on C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", type=Path, default=ROOT / "outputs/steadydancer_davis_c500"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.work.resolve()),
        "TIANYI_MUXI_OMP_NUM_THREADS": "1",
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/steadydancer:/opt/tianyi/one-to-all/deps:/opt/tianyi/wan-dancer/deps:/opt/tianyi/liveportrait/deps",
    }
    evaluator = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "--bash",
        "-ec",
        'export STEADYDANCER_SOURCE=/opt/tianyi/steadydancer; exec python3 -B -m evaluation.steadydancer_davis.evaluate --work /outputs --stage "$1"',
        "bash",
    ]
    subprocess.run([*evaluator, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/steadydancer_14b/run.sh",
            "/outputs/samples.json",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluator, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
