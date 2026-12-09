"""Evaluate an image generator on its recorded COCO condition benchmark."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Model directory under tianyi/models"
    )
    parser.add_argument("--output-dir", type=Path)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--generate-only", action="store_true")
    phases.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(
        (ROOT / "tianyi/models" / args.model / "config.json").read_text()
    )
    dataset = config.get("condition_dataset", "coco_control")
    subset = (
        Path(config["condition_fixtures"]).stem
        if "condition_fixtures" in config
        else f"{dataset}25"
    )
    if "condition_indices" in config:
        subset = f"{dataset}{len(config['condition_indices'])}"
    output = (args.output_dir or Path("outputs") / args.model / subset).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    benchmark = [
        launcher,
        config.get("condition_profile", "a100-cu124-py310"),
        "python",
        "-m",
        f"evaluation.{dataset}._benchmark",
    ]
    if not args.score_only:
        subprocess.run([*benchmark, "prepare", args.model], check=True, env=env)
        subprocess.run(
            [
                ROOT / "tianyi/models" / args.model / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            check=True,
            env=env,
        )
    if args.generate_only:
        return
    subprocess.run([*benchmark, "score", args.model], check=True, env=env)


if __name__ == "__main__":
    main()
