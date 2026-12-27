"""Evaluate the frozen STS-B sentence pairs on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ascend910b import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("wan_umt5_q4_k_m",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "glue_stsb32_ascend910b"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/ComfyUI:/opt/comfy:/opt/sd15",
    }
    benchmark = [
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.glue_stsb32.evaluate",
    ]
    subprocess.run(
        [*benchmark, "prepare", "--work-dir", "/outputs"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.json",
            "--output",
            "/outputs/embeddings.npy",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
