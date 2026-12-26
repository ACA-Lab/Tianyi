"""Run the 15-clip VidXTend evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["vidxtend"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/vidxtend-mlu590")
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vidxtend",
            "-m",
            "evaluation.msrvtt_vidxtend._evaluate_MLU590",
            "--output-dir",
            "/outputs",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
