"""Score both InvSR noise predictors on 96 Commons portraits on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("invsr",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/invsr/muxic500"
    )
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/invsr/src:/opt/tianyi/invsr",
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.invsr.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
