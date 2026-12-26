"""Run the DAVIS watercolor editing evaluation on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["vidtome"], default="vidtome")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/vidtome/davis-muxic500"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vidtome",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'exec env PATH=/opt/tianyi/ffmpeg44/bin:$PATH python3 -m evaluation.davis_vidtome.score "$@"',
            "vidtome",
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
