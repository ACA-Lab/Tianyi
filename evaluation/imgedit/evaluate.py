"""Run Tianyi's fixed 50-image subset of the ImgEdit single-turn benchmark."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(
    benchmark="imgedit",
    settings="imgedit_instructions.json",
    dataset_profile="a100-cu124-py310-cpu",
):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        required=True,
        help="Image-editing model directory under tianyi/models",
    )
    p.add_argument("--output-dir", type=Path)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run the first source image and its Judge assessment",
    )
    args = p.parse_args()
    directory = (args.output_dir or Path("outputs") / args.model) / (
        f"{benchmark}-smoke" if args.smoke else f"{benchmark}50"
    )
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory.resolve())}
    launcher = ROOT / "scripts/run_a100.sh"
    model = ROOT / "tianyi/models" / args.model
    benchmark_args = ["1" if args.smoke else "50"]
    task_file = model / settings
    if task_file.is_file():
        benchmark_args.append(str(task_file.relative_to(ROOT)))
    descriptions = (
        Path("evaluation") / benchmark / "source_descriptions" / f"{args.model}.json"
    )
    if (ROOT / descriptions).is_file():
        benchmark_args.extend(["--source-descriptions", str(descriptions)])
    subprocess.run(
        [
            launcher,
            dataset_profile,
            "python",
            "-m",
            f"evaluation.{benchmark}._benchmark",
            *benchmark_args,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    judge_args = []
    config = model / "config.json"
    if benchmark == "imgedit" and config.is_file():
        options = json.loads(config.read_text())
        excluded = options.get("imgedit_primary_excluded_ids")
        if excluded and not args.smoke:
            judge_args.extend(["--primary-exclude", *excluded])
        if options.get("imgedit_fast_processor"):
            judge_args.append("--fast-processor")
    subprocess.run(
        [
            launcher,
            "a100-cu124-imgedit-eval",
            "python",
            "-m",
            "evaluation.imgedit._judge",
            *judge_args,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
