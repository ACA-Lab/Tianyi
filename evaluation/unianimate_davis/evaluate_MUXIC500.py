"""Generate and score the three UniAnimate-DiT DAVIS-2017 clips on C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/unianimate_davis_muxic500")
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/unianimate:/opt/tianyi/hi3d/deps",
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
    }
    evaluate = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.unianimate_davis.protocol",
    ]
    subprocess.run([*evaluate, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/unianimate_dit/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*evaluate, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
