"""Evaluate TripoSR on Google Scanned Objects on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATHS = (
    "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/triposr:/opt/tianyi/triposr/deps:"
    "/opt/tianyi/openlrm/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/lucidfusion/deps"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("triposr",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso_triposr"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_triposr.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": MODEL_PATHS,
        },
        check=True,
    )


if __name__ == "__main__":
    main()
