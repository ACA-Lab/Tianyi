"""Generate and score the frozen LTX-2.3 Canny walking clip on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import FIXTURE, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("ltx23_chinese_drama_canny",), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or Path("outputs") / args.model / "ltx_canny_alignment_mlu590"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--ltx-restoration",
        "-m",
        "evaluation.ltx_canny_alignment._benchmark",
    ]
    subprocess.run([*benchmark, "prepare", "/outputs"], env=env, check=True)
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--guides",
            "/outputs/guides",
            "--prompt",
            FIXTURE["prompt"],
            "--seed",
            str(FIXTURE["seed"]),
            "--output",
            "/outputs/generated.mp4",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*benchmark, "score", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
