"""Run the five-asset Sculpt4D benchmark and score the resulting meshes."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["sculpt4d"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/MLU_590/sculpt4d/mv4dbench"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    if not args.score_only:
        subprocess.run(
            [
                RUN,
                "--sculpt4d-eval",
                "-m",
                "evaluation.mv4dbench_sculpt4d.prepare",
                "--folder",
                "/outputs",
            ],
            env=env,
            check=True,
        )
        for entry in fixtures:
            asset = entry["asset"]
            subprocess.run(
                [
                    ROOT / "tianyi/platforms/MLU_590/sculpt4d/run.sh",
                    "--input-dir",
                    f"/outputs/dataset/{asset}/frames",
                    "--output-dir",
                    f"/outputs/generated/{asset}",
                    "--steps",
                    "12",
                    "--seed",
                    str(entry["seed"]),
                ],
                env=env,
                check=True,
            )
    subprocess.run(
        [
            RUN,
            "--sculpt4d-eval",
            "-m",
            "evaluation.mv4dbench_sculpt4d.score",
            "--folder",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
