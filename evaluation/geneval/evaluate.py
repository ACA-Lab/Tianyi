"""Generate and score images with the A100 GenEval protocol."""

import argparse
import json
import os
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = "/opt/geneval/prompts/evaluation_metadata.jsonl"


def load_prompts(count, indices=None):
    if indices is not None and len(indices) != count:
        raise ValueError(f"Expected {count} GenEval row indices, found {len(indices)}")
    num_rows = max(indices) + 1 if indices else count
    result = subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-eval-cpu",
            "head",
            "-n",
            str(num_rows),
            PROMPTS,
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    if len(rows) != num_rows:
        raise ValueError(f"Expected {num_rows} GenEval prompts, found {len(rows)}")
    return [rows[index] for index in indices] if indices else rows


def write_requests(
    directory,
    prompts,
    *,
    with_references=False,
    overrides=None,
    fixed_reference=None,
    prompt_suffix="",
):
    with (directory / "requests.jsonl").open("w") as requests:
        for index, metadata in enumerate(prompts):
            sample = Path("images") / f"{index:05d}"
            (directory / sample).mkdir(parents=True, exist_ok=True)
            (directory / sample / "metadata.jsonl").write_text(
                json.dumps(metadata) + "\n"
            )
            request = {
                "prompt": metadata["prompt"] + prompt_suffix,
                "seed": 42 + index,
                "output": str(Path("/outputs") / sample / "samples/00000.png"),
            }
            if with_references:
                request["image"] = str(Path("/outputs/references") / f"{index:05d}.png")
            if fixed_reference is not None:
                request["image"] = str(fixed_reference)
            if overrides:
                request.update(overrides.get(str(index), {}))
            requests.write(json.dumps(request) + "\n")


def run_inference(script, directory, env, group_size=None):
    requests = directory / "requests.jsonl"
    if group_size is None:
        subprocess.run(
            [script, "--requests", "/outputs/requests.jsonl"], env=env, check=True
        )
        return

    # Some samplers carry RNG state from one prompt to the next within a process.
    lines = requests.read_text().splitlines(keepends=True)
    for start in range(0, len(lines), group_size):
        group = directory / f"requests-{start:05d}.jsonl"
        group.write_text("".join(lines[start : start + group_size]))
        subprocess.run(
            [script, "--requests", f"/outputs/{group.name}"], env=env, check=True
        )


def record_refusals(directory, results, prompts):
    with results.open("a") as file:
        for index, metadata in enumerate(prompts):
            output = Path("images") / f"{index:05d}" / "samples/00000.png"
            refusal = directory / output.with_suffix(".refusal.txt")
            if refusal.is_file():
                row = {
                    "filename": str(Path("/outputs") / output),
                    "tag": metadata["tag"],
                    "prompt": metadata["prompt"],
                    "correct": False,
                    "reason": refusal.read_text().strip(),
                    "metadata": json.dumps(metadata),
                    "details": "{}",
                }
                file.write(json.dumps(row) + "\n")


def summarize(results, prompts):
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    rows.sort(key=lambda row: int(Path(row["filename"]).parents[1].name))
    positions = [int(Path(row["filename"]).parents[1].name) for row in rows]
    if (
        positions != list(range(len(prompts)))
        or [json.loads(row["metadata"]) for row in rows] != prompts
    ):
        raise ValueError(
            "GenEval results must cover each requested prompt exactly once"
        )
    by_category = defaultdict(list)
    for row in rows:
        by_category[row["tag"]].append(row["correct"])
    accuracy = {tag: statistics.mean(values) for tag, values in by_category.items()}
    return {
        "geneval_records": len(rows),
        "accuracy_by_category": accuracy,
        "geneval_overall": statistics.mean(accuracy.values()),
    }


def generate(model, directory, prompts, config, env, fixed_reference, prompt_suffix):
    fixture = config.get("geneval_references")
    write_requests(
        directory,
        prompts,
        with_references=bool(fixture),
        overrides=config.get("geneval_request_overrides"),
        fixed_reference=fixed_reference,
        prompt_suffix=prompt_suffix or config.get("geneval_prompt_suffix", ""),
    )
    if fixture:
        subprocess.run(
            [
                ROOT / "scripts/run_a100.sh",
                "a100-cu124-py310",
                "python",
                "-m",
                "evaluation.geneval.coco_references",
                Path("evaluation/geneval") / fixture,
                "/outputs/requests.jsonl",
            ],
            check=True,
            env=env,
        )
    run_inference(
        ROOT / "tianyi/models" / model / "run.sh",
        directory,
        env,
        config.get("geneval_group_size"),
    )


def score(directory, prompts, env, *, device="cuda"):
    profile = "a100-cu117-eval-cpu" if device == "cpu" else "a100-cu117-eval"
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            profile,
            "python",
            "-m",
            "evaluation.geneval._detect",
            "/outputs/images",
            "/outputs/geneval_results.jsonl",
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


def evaluate(
    model,
    directory,
    *,
    smoke=False,
    full=False,
    fixed_reference=None,
    prompt_suffix="",
    score_only=False,
    generate_only=False,
):
    count = 1 if smoke else (553 if full else 100)
    config_path = ROOT / "tianyi/models" / model / "config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    indices = config.get("geneval_rows") if not full else None
    prompts = load_prompts(count, indices[:count] if indices is not None else None)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(directory.resolve())}
    if not score_only:
        directory.mkdir(parents=True, exist_ok=True)
        generate(model, directory, prompts, config, env, fixed_reference, prompt_suffix)
    if generate_only:
        return None
    return score(directory, prompts, env, device=config.get("geneval_device", "cuda"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Model directory under tianyi/models"
    )
    parser.add_argument("--output-dir", type=Path, help="Parent directory for the run")
    coverage = parser.add_mutually_exclusive_group()
    coverage.add_argument(
        "--full", action="store_true", help="Score all 553 GenEval prompts"
    )
    coverage.add_argument(
        "--smoke",
        action="store_true",
        help="Check the first image in a separate smoke directory",
    )
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--generate-only", action="store_true", help="Generate the frozen image batch"
    )
    stage.add_argument(
        "--score-only", action="store_true", help="Score images from an existing run"
    )
    args = parser.parse_args()
    base = args.output_dir or Path("outputs") / args.model
    run_name = (
        "geneval-smoke" if args.smoke else ("geneval553" if args.full else "geneval100")
    )
    directory = base / run_name
    metrics = evaluate(
        args.model,
        directory,
        smoke=args.smoke,
        full=args.full,
        score_only=args.score_only,
        generate_only=args.generate_only,
    )
    if args.generate_only:
        return
    print(
        f"GenEval ({metrics['geneval_records']} images): {metrics['geneval_overall']:.5f} · {directory}"
    )


if __name__ == "__main__":
    main()
