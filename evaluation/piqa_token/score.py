"""Compare the two llama.cpp solution scores with each PIQA answer."""

import argparse
import json
from importlib import import_module
from pathlib import Path

from evaluation.piqa.data import questions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--platform", choices=("A100", "MUXI_C500"), default="A100")
    args = parser.parse_args()
    rows = questions()
    root = "models" if args.platform == "A100" else "platforms.MUXI_C500"
    results = import_module(f"tianyi.{root}.{args.model}.infer").rank(rows)
    for row, result in zip(rows, results, strict=True):
        result.update(
            dataset_index=row["index"],
            reference=row["label"],
            correct=result["prediction"] == row["label"],
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    correct = sum(r["correct"] for r in results)
    metrics = {
        "correct": correct,
        "sample_count": len(results),
        "accuracy": correct / len(results),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
