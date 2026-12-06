"""Evaluate CLIP4Clip retrieval on the MSR-VTT subset with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["clip4clip"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/clip4clip/msrvtt-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clip4clip",
            "-c",
            "from evaluation.msrvtt_clip4clip.evaluate import main; "
            "from tianyi.platforms.MLU_590.clip4clip.infer import load_model; "
            "main(load_model)",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
