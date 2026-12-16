"""Run Sculpt4D on the five MV4DBench sequences using MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/sculpt4d-muxic500/mv4dbench"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/sculpt4d/deps:/opt/tianyi/hunyuan3d2/deps"
    )
    runner = ROOT / "scripts/run_muxic500.sh"

    def run_cpu(stage):
        subprocess.run(
            [
                runner,
                "--cpu",
                "-m",
                f"evaluation.mv4dbench_sculpt4d.{stage}",
                "--folder",
                "/outputs",
            ],
            env=env,
            check=True,
        )

    if not args.score_only:
        run_cpu("prepare")
        fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
        for entry in fixtures:
            asset = entry["asset"]
            subprocess.run(
                [
                    ROOT / "tianyi/platforms/MUXI_C500/sculpt4d/run.sh",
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
    run_cpu("score")


if __name__ == "__main__":
    main()
