"""Evaluate C500 image and text retrieval on 100 iNaturalist flower photos."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["clip_vit_l14", "laion_clip_h14", "metaclip_h14", "siglip_so400m_384"],
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "inaturalist_text"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.inaturalist_text.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.57",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
