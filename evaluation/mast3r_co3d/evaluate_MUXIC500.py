"""Evaluate the frozen MASt3R CO3D pose pairs on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/mast3r_co3d_muxic500")
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/benchmark-data",
    }
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.mast3r_co3d.evaluate",
        "--output-dir",
        "/outputs",
        "--stage",
    ]
    subprocess.run([*cpu, "prepare"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/mast3r/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
            "--output",
            "/outputs/poses.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
