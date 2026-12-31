"""Score three DAVIS pose sequences with UniAnimate-DiT on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("unianimate_dit",))
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/unianimate_davis"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/unianimate:/opt/wan:/opt/vbench:/opt/comfy",
    }
    protocol = [
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.unianimate_davis.protocol",
    ]
    subprocess.run([*protocol, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B/unianimate_dit/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*protocol, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
