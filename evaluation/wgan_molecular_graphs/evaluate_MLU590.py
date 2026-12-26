"""Evaluate RDKit validity for 1,000 WGAN graphs on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["wgan_molecular_graphs"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--wgan-graphs",
            "-c",
            "from evaluation.wgan_molecular_graphs.evaluate import main; "
            "from tianyi.platforms.MLU_590.wgan_molecular_graphs.infer import generate; "
            "main(generate)",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
