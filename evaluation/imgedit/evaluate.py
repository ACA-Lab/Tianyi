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
    *,
    ascend=False,
    judge_451=(),
    judge_pillow12=(),
    fast_processor_models=(),
    prepare_module=None,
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
    stage = p.add_mutually_exclusive_group()
    stage.add_argument("--generate-only", action="store_true")
    stage.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    model = ROOT / "tianyi/models" / args.model
    config = model / "config.json"
    options = (
        json.loads(config.read_text())
        if benchmark == "imgedit" and config.is_file()
        else {}
    )
    excluded = [] if args.smoke else options.get("imgedit_excluded_ids", [])
    count = 50 - len(excluded)
    directory = (args.output_dir or Path("outputs") / args.model) / (
        f"{benchmark}-smoke" if args.smoke else f"{benchmark}{count}"
    )
    if ascend:
        directory = directory.with_name(directory.name + "-ascend910b")
    directory.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory.resolve())}
    runner = model / "run.sh"
    if ascend:
        runner = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
        prepare = score = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    else:
        launcher = ROOT / "scripts/run_a100.sh"
        prepare = [launcher, dataset_profile, "python"]
        score = [launcher, "a100-cu124-imgedit-eval", "python"]
    if not args.score_only:
        benchmark_args = ["1" if args.smoke else "50"]
        task_file = model / settings
        if task_file.is_file():
            benchmark_args.append(str(task_file.relative_to(ROOT)))
        descriptions = (
            Path("evaluation")
            / benchmark
            / "source_descriptions"
            / f"{args.model}.json"
        )
        if (ROOT / descriptions).is_file():
            benchmark_args.extend(["--source-descriptions", str(descriptions)])
        if excluded:
            benchmark_args.extend(["--exclude", *map(str, excluded)])
        subprocess.run(
            [
                *prepare,
                "-m",
                prepare_module or f"evaluation.{benchmark}._benchmark",
                *benchmark_args,
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                runner,
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    if args.generate_only:
        return
    if ascend and args.model in judge_pillow12:
        env["TIANYI_ASCEND_PYTHONPATH"] = (
            "/opt/tianyi/imgedit-judge"
            if args.model in judge_451
            else "/opt/comfy-qwen"
        )
    elif ascend and args.model in judge_451:
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/sd15"
    subprocess.run(
        [
            *score,
            "-m",
            "evaluation.imgedit._judge",
            *(["--device-map", "npu:0"] if ascend else []),
            *(
                ["--fast-processor"]
                if args.model in fast_processor_models
                or options.get("imgedit_fast_processor")
                else []
            ),
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
