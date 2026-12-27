"""Evaluate LAMP Motion21 on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/lamp_motion21/ascend910b"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/lamp:/opt/wan",
    }
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.lamp_motion21.evaluate import main; "
            "from tianyi.platforms.Ascend_910B.lamp_qwen25_vl.infer import generate, load_model; "
            "main(load_model=load_model, generate=generate)",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
