"""Evaluate Reloc3r-512 on CO3D with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("reloc3r_512",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model / "co3d_reloc3r"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--reloc3r",
            "-c",
            "from evaluation.co3d_reloc3r.score import main; "
            "from tianyi.platforms.MLU_590.reloc3r_512.infer import set_precision; "
            'set_precision(); main(device="mlu:0")',
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
