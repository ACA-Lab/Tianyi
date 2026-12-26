"""Run the Obscura Remova author demo on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import download

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("obscura_remova",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "author-demo-mlu590"
    ).resolve()
    download(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--ltx-restoration",
        "-m",
        "evaluation.obscura_remova_demo.evaluate",
    ]
    subprocess.run(
        [*benchmark, "prepare", "--work-dir", "/outputs"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--guide-dir",
            "/outputs/guide",
            "--prompt",
            "Remove the window curtains from the foreground.",
            "--seed",
            "42",
            "--output",
            "/outputs/generated.mp4",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
