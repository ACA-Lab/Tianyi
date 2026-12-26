"""Score AniDoc on the author's sample4 reference image and driving video."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["anidoc"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/anidoc_motion")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    work = args.output_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(work)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "scripts/run_mlu590.sh",
                "--anidoc",
                "-m",
                "evaluation.anidoc_motion.sample4_MLU590",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--anidoc",
            "-m",
            "evaluation.anidoc_motion.evaluate",
            "--score-only",
            "--work-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
