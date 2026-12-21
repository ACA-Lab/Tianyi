"""Evaluate Reloc3r-512 on MetaX C500 with the 25-scene CO3D subset."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("reloc3r_512",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "co3d_reloc3r_muxic500"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.co3d_reloc3r.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/reloc3r:/opt/tianyi/da3:/opt/tianyi/benchmark-data"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
