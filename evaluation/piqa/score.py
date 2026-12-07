"""Score two PIQA solutions by character-normalized conditional log likelihood."""

import argparse
import json
import random
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from evaluation.piqa.data import questions
from tianyi.models.continuation_likelihood import log_likelihood


def main(platform="tianyi.models", device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    tokenizer, model = import_module(f"{platform}.{args.model}.infer").load()
    predictions = []
    for row in questions():
        index = row["index"]
        prompt = f"Question: {row['goal']}\nAnswer:"
        scores = []
        for answer in (row["sol1"], row["sol2"]):
            total = log_likelihood(model, tokenizer, prompt, answer, device)
            scores.append(
                {
                    "sum_logprob": total,
                    "chars": len(answer),
                    "normalized": total / len(answer),
                }
            )
        predicted = int(scores[1]["normalized"] > scores[0]["normalized"])
        predictions.append(
            {
                "dataset_index": index,
                "scores": scores,
                "prediction": predicted,
                "reference": row["label"],
                "correct": predicted == row["label"],
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "predictions.json").write_text(
        json.dumps(predictions, indent=2) + "\n"
    )
    correct = sum(row["correct"] for row in predictions)
    summary = {
        "sample_count": len(predictions),
        "correct": correct,
        "accuracy": correct / len(predictions),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
