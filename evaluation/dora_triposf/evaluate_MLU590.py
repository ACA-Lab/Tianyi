"""Evaluate TripoSF mesh reconstruction with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("triposf",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model / "dora_triposf"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--triposf",
            "-c",
            "from evaluation.dora_triposf.score import main; "
            "from tianyi.platforms.MLU_590.triposf.infer import load_model; "
            "main(model_loader=load_model)",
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
