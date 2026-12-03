"""Prepare the recorded STS-B subset and score sentence similarity."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from scipy.stats import spearmanr

from evaluation.glue_stsb.score import DATASET, REVISION, VALIDATION


def select_pairs(rows):
    labelled = [
        row
        for row in rows[:100]
        if 0 <= row["label"] <= 5 and row["sentence1"] and row["sentence2"]
    ]
    return sorted(random.Random(42).sample(labelled, 32), key=lambda row: row["idx"])


def prepare(work_dir):
    parquet = hf_hub_download(
        DATASET, VALIDATION, revision=REVISION, repo_type="dataset"
    )
    pairs = select_pairs(pq.read_table(parquet).to_pylist())
    texts = [pair[key] for pair in pairs for key in ("sentence1", "sentence2")]
    work_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in (("pairs.json", pairs), ("requests.json", texts)):
        (work_dir / name).write_text(json.dumps(payload, indent=2) + "\n")


def summarize(rows):
    gold = [row["label"] for row in rows]
    predicted = [row["cosine"] for row in rows]
    return {
        "samples": len(rows),
        "spearman_rho": float(spearmanr(gold, predicted).statistic),
    }


def score(work_dir):
    pairs = json.loads((work_dir / "pairs.json").read_text())
    vectors = torch.from_numpy(np.load(work_dir / "embeddings.npy"))
    if (
        vectors.ndim != 2
        or len(vectors) != 2 * len(pairs)
        or not vectors.isfinite().all()
    ):
        raise ValueError("Expected two finite embeddings per sentence pair.")
    rows = [
        {
            "idx": pair["idx"],
            "label": pair["label"],
            "cosine": torch.dot(vectors[2 * i], vectors[2 * i + 1]).item(),
        }
        for i, pair in enumerate(pairs)
    ]
    result = {**summarize(rows), "rows": rows}
    (work_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result["spearman_rho"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work_dir)
    else:
        score(args.work_dir)


if __name__ == "__main__":
    main()
