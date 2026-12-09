"""Evaluate Lucy-Edit-Dev on MetaX C500 with the FiVE-Bench CPU scorer."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/lucy_edit_dev/fivebench"
    )
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()

    command = [ROOT / "scripts/run_muxic500.sh"]
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:"
            "/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23:"
            "/opt/tianyi/httpx-0.28:/opt/tianyi/fivebench"
        ),
    }
    prediction_args = []
    if args.predictions:
        command.append("--cpu")
        env["TIANYI_ASSET_DIR"] = str(args.predictions.resolve())
        prediction_args = ["--predictions", "/assets"]
    subprocess.run(
        [
            *command,
            "-c",
            "from evaluation.fivebench.evaluate import main; main(default_device='cpu')",
            "--output",
            "/outputs",
            *prediction_args,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
