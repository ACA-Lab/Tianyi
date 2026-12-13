"""Generate and score the two published ImageDream SDXL examples."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("imagedream_pixel",), required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagedream_sdxl-mlu590"
    ).resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
                "--requests",
                "/outputs/requests.json",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--imagedream-pixel",
            "-m",
            "evaluation.imagedream_sdxl.score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
