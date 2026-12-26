"""Evaluate the frozen STS-B sentence pairs on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("wan_umt5_q4_k_m",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "glue_stsb32_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/benchmark-data",
    }
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.glue_stsb32.evaluate",
    ]
    subprocess.run([*cpu, "prepare", "--work-dir", "/outputs"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.json",
            "--output",
            "/outputs/embeddings.npy",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
