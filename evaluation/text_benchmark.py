"""Launch a text benchmark in the A100 image with its model-specific output directory."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(benchmark, description, *, profile="a100-cu124-parquet19", split_stages=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    stage = []
    if split_stages:
        phases = parser.add_mutually_exclusive_group()
        phases.add_argument(
            "--generate-only",
            action="append_const",
            const="--generate-only",
            dest="stage",
        )
        phases.add_argument(
            "--score-only", action="append_const", const="--score-only", dest="stage"
        )
    args = parser.parse_args()
    if split_stages:
        stage = args.stage or []
    config_file = ROOT / "tianyi/models" / args.model / "config.json"
    profile = json.loads(config_file.read_text()).get("evaluation_profile", profile)
    dest = (args.output_dir or (ROOT / "outputs" / args.model / benchmark)).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            profile,
            "python",
            "-m",
            f"evaluation.{benchmark}.score",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
            *stage,
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(dest)},
        check=True,
    )
