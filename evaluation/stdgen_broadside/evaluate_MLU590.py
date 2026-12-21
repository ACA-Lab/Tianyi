"""Reconstruct eight Broadside avatars on MLU590 and measure surface distance."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["stdgen"], default="stdgen")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/stdgen_broadside_mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "scripts/run_mlu590.sh",
                "--stdgen-prepare",
                "-m",
                "evaluation.stdgen_broadside.fixture",
            ],
            env=env,
            check=True,
        )
        for row in json.loads((DATASET / "fixtures.json").read_text()):
            name = row["name"]
            subprocess.run(
                [
                    ROOT / "tianyi/platforms/MLU_590/stdgen/run.sh",
                    "--image",
                    f"/outputs/fixtures/{name}/front.png",
                    "--output-dir",
                    f"/outputs/generated/{name}",
                    "--seed",
                    str(row["seed"]),
                ],
                env=env,
                check=True,
            )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--stdgen-score",
            "-m",
            "evaluation.stdgen_broadside.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
