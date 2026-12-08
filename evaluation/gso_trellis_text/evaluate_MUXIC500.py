"""Evaluate TRELLIS text generation on Google Scanned Objects with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("trellis_text_base", "trellis_text_large", "trellis_text_xlarge"),
        default="trellis_text_base",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso_muxic500"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/trellis-muxic500:/opt/tianyi/triposg/deps:"
            "/opt/tianyi/trellis-muxic500/deps"
        ),
    }
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_trellis_text.evaluate",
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
