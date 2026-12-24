"""Generate and score a GenEval run on MLU590."""

import argparse
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.geneval.evaluate import (
    PROMPTS,
    ROOT,
    record_refusals,
    run_inference,
    summarize,
    write_requests,
)

MODELS = ROOT / "tianyi/platforms/MLU_590"
CONTAINER = ROOT / "scripts/run_mlu590.sh"
SCORER = (CONTAINER, "--score")


def evaluate(
    model, directory, count, *, fixed_reference=None, prompt_suffix="", score_only=False
):
    config_path = ROOT / "tianyi/models" / model / "config.json"
    config = json.loads(config_path.read_text())
    platform = MODELS / model / "config.json"
    options = json.loads(platform.read_text()) if platform.is_file() else {}
    scorer = SCORER
    if options.get("geneval_device") == "cpu":
        scorer = (CONTAINER, "--geneval-cpu")
    elif options.get("geneval_disable_matmul_tf32"):
        scorer = (CONTAINER, "--score-no-tf32")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory.resolve())}
    directory.mkdir(parents=True, exist_ok=True)

    read_prompts = f"import sys; sys.stdout.write(open({PROMPTS!r}).read())"
    metadata = subprocess.check_output(
        [*scorer, "-c", read_prompts], env=env, text=True
    ).splitlines()
    indices = range(count) if count == 553 else config.get("geneval_rows", range(count))
    prompts = [json.loads(metadata[index]) for index in indices[:count]]
    if len(prompts) != count:
        raise ValueError(f"Expected {count} GenEval prompts, found {len(prompts)}")

    if score_only:
        return score(directory, prompts, scorer, env)

    fixture = config.get("geneval_references")
    if fixture and count == 553 and fixture != "coco_val2014_553.jsonl":
        raise ValueError("The COCO reference set only covers 100 GenEval prompts")
    write_requests(
        directory,
        prompts,
        with_references=bool(fixture),
        overrides=config.get("geneval_request_overrides"),
        fixed_reference=fixed_reference,
        prompt_suffix=prompt_suffix or config.get("geneval_prompt_suffix", ""),
    )

    run = partial(subprocess.run, env=env, check=True)
    requests = "/outputs/requests.jsonl"
    if fixture:
        run(
            [
                *scorer,
                "-m",
                "evaluation.geneval.coco_references",
                Path("evaluation/geneval") / fixture,
                requests,
            ]
        )
    run_inference(
        MODELS / model / "run.sh", directory, env, config.get("geneval_group_size")
    )
    return score(directory, prompts, scorer, env)


def score(directory, prompts, scorer, env):
    subprocess.run(
        [
            *scorer,
            "-m",
            "evaluation.geneval._detect",
            "/outputs/images",
            "/outputs/geneval_results.jsonl",
            *(["--clip-gelu"] if len(prompts) == 553 else []),
        ],
        env=env,
        check=True,
    )

    results = directory / "geneval_results.jsonl"
    record_refusals(directory, results, prompts)
    metrics = summarize(results, prompts)
    (directory / "geneval_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, help="Parent directory for the run")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true", help="Score the first prompt")
    group.add_argument(
        "--full", action="store_true", help="Score all 553 GenEval prompts"
    )
    parser.add_argument(
        "--score-only",
        type=Path,
        metavar="RUN",
        help="Score an existing GenEval run directory",
    )
    args = parser.parse_args()
    if not (MODELS / args.model / "run.sh").is_file():
        parser.error(f"Model {args.model!r} has no MLU590 inference entry")

    base = args.output_dir or Path("outputs") / args.model
    count = 1 if args.smoke else (553 if args.full else 100)
    directory = base / (
        "geneval-smoke-mlu590" if args.smoke else f"geneval{count}-mlu590"
    )
    if args.score_only:
        directory = args.score_only
        if not (directory / "images").is_dir():
            parser.error("--score-only expects a run directory containing images/")
    metrics = evaluate(
        args.model, directory, count, score_only=args.score_only is not None
    )
    print(
        f"GenEval ({metrics['geneval_records']} images): {metrics['geneval_overall']:.5f} · {directory}"
    )


if __name__ == "__main__":
    main()
