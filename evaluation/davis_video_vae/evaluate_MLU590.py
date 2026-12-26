"""Evaluate video VAE reconstruction on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIMES = {"prunavaed": "--prunavaed", "wan21_vae": "--wan21-vae"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=RUNTIMES)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "davis-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            RUNTIMES[args.model],
            "-c",
            "from evaluation.davis_video_vae.score import main; "
            "main(model_package='tianyi.platforms.MLU_590', device='mlu')",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
