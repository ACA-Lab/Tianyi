"""Evaluate TriplaneGaussian on registered GSO fixtures with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / "gso_triplanegaussian"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/triplanegaussian:/opt/tianyi/triplanegaussian/point-e:/opt/tianyi/triplanegaussian/deps:/opt/tianyi/lucidfusion/deps",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_triplanegaussian.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
