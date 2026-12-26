"""Evaluate Emu3.5 image reconstruction on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("emu35_vision_tokenizer",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir
        or ROOT / "outputs" / args.model / "nyuv2_reconstruction_ascend910b"
    )
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.nyuv2_reconstruction.score",
            "--model",
            args.model,
            "--device",
            "npu",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/emu35:/opt/tianyi/da3",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
