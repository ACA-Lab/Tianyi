"""Score all 57 MMLU subjects with the pinned EleutherAI harness."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp

from huggingface_hub import snapshot_download


def score_tasks(config, checkpoint, tasks, output, gpu=None):
    model_args = {
        "pretrained": checkpoint,
        "dtype": "bfloat16",
        "max_length": config["max_length"],
        "trust_remote_code": False,
        "use_fast_tokenizer": True,
        **config.get("model_args", {}),
    }
    seeds = config.get("seeds", [42, 42, 42, 42])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "lm_eval",
            "run",
            "--model",
            "hf",
            "--model_args",
            json.dumps(model_args),
            "--tasks",
            tasks,
            "--num_fewshot",
            "5",
            "--batch_size",
            str(config.get("batch_size", 1)),
            "--device",
            "cuda:0",
            "--seed",
            ",".join(map(str, seeds)),
            *config["chat_options"],
            "--log_samples",
            "--output_path",
            str(output),
        ],
        check=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu} if gpu else None,
    )


def merge_shards(subjects, directories):
    scores = {}
    for tasks, directory in zip(subjects, directories, strict=True):
        for task in tasks:
            (log,) = directory.glob(f"samples_{task}_*.jsonl")
            with log.open() as file:
                answers = [json.loads(line)["acc"] for line in file]
            scores[task] = {"correct": int(sum(answers)), "questions": len(answers)}
    count = sum(s["questions"] for s in scores.values())
    if len(scores) != 57 or count != 14042:
        raise ValueError(
            f"Incomplete MMLU results: {len(scores)} subjects, {count} questions"
        )
    correct = sum(s["correct"] for s in scores.values())
    return {
        "accuracy": correct / count,
        "correct": correct,
        "questions": count,
        "per_subject": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attn-implementation", choices=("eager",))
    parser.add_argument("--single-device", action="store_true")
    args = parser.parse_args()
    model_dir = Path("tianyi/models") / args.model
    config = json.loads((model_dir / "config.json").read_text())
    if args.attn_implementation:
        config.setdefault("model_args", {})["attn_implementation"] = (
            args.attn_implementation
        )
    checkpoint = snapshot_download(**config["checkpoint"])
    if args.single_device or "subject_shards" not in config:
        score_tasks(config, checkpoint, "mmlu", args.output_dir)
        return
    subjects = json.loads((model_dir / config["subject_shards"]).read_text())
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).splitlines()
    run_dir = Path(mkdtemp(prefix="shards-", dir=args.output_dir))
    directories = [run_dir / f"group-{i}" for i in range(len(subjects))]
    with ThreadPoolExecutor(max_workers=len(subjects)) as pool:
        workers = [
            pool.submit(
                score_tasks,
                config,
                checkpoint,
                ",".join(tasks),
                directory / "results.json",
                gpu,
            )
            for tasks, directory, gpu in zip(subjects, directories, gpus, strict=True)
        ]
        for worker in workers:
            worker.result()
    result = merge_shards(subjects, directories)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['correct']}/{result['questions']} ({result['accuracy']:.6f})")


if __name__ == "__main__":
    main()
