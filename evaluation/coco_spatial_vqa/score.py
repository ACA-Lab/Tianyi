"""Measure exact-match accuracy on COCO above/below questions."""

import argparse
import json
import multiprocessing
import re
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

from evaluation.geneval.coco_references import coco_photo


def question(joint):
    return (
        f"For the largest clearly visible person in the image, is the person's {joint} "
        "above or below their nose? Answer with exactly one word: above or below."
    )


def score_answer(text, label):
    match = re.fullmatch(r"\s*(above|below)\s*[.!?,;:]*\s*", text, flags=re.IGNORECASE)
    return bool(match and match[1].lower() == label)


def answer_shard(module, directory, rows, device):
    infer = import_module(module)
    processor, model = infer.load(directory, device)
    results = []
    for position, row in rows:
        prompt = question(row["joint"])
        label = "above" if row["joint_y"] < row["nose_y"] else "below"
        seed = 42 + position
        raw = infer.answer(processor, model, coco_photo(row), prompt, seed)
        results.append(
            {
                "image_id": row["image_id"],
                "prompt": prompt,
                "seed": seed,
                "label": label,
                "answer": raw,
                "correct": score_answer(raw, label),
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--c500", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in Path(__file__).with_name("questions.jsonl").read_text().splitlines()
    ]
    package = "tianyi.platforms.MUXI_C500" if args.c500 else "tianyi.models"
    module = f"{package}.{args.model}.infer"
    directory = import_module(module).checkpoint()
    indexed_rows = list(enumerate(rows))
    if args.c500:
        answers = answer_shard(module, directory, indexed_rows, "cuda:0")
    else:
        with ProcessPoolExecutor(
            max_workers=2, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            shards = [
                pool.submit(
                    answer_shard,
                    module,
                    directory,
                    indexed_rows[i : i + 50],
                    f"cuda:{i // 50}",
                )
                for i in (0, 50)
            ]
            answers = [item for shard in shards for item in shard.result()]
    correct = sum(item["correct"] for item in answers)
    metrics = {
        "accuracy": correct / len(answers),
        "correct": correct,
        "total": len(answers),
    }
    for label in ("above", "below"):
        group = [item for item in answers if item["label"] == label]
        metrics[label] = {
            "correct": sum(item["correct"] for item in group),
            "total": len(group),
        }
    (args.output_dir / "answers.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in answers)
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
