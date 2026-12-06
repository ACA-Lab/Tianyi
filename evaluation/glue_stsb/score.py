import argparse
import csv
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr, spearmanr

DATASET = "nyu-mll/glue"
REVISION = "fd35e7e79d2265b75ed4ffcdeaf5bd3023e306f2"
VALIDATION = "stsb/validation/0000.parquet"


def score(rows):
    gold = [float(row["gold_sts_score"]) for row in rows]
    predicted = [float(row["cosine_similarity"]) for row in rows]
    if len(rows) != 1500 or not np.isfinite(predicted).all():
        raise ValueError("STS-B requires 1,500 finite cosine similarities")
    return {
        "examples": len(rows),
        "spearman_rho": float(spearmanr(gold, predicted).statistic),
        "pearson_r": float(pearsonr(gold, predicted).statistic),
    }


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(
        description="Score all GLUE STS-B validation pairs"
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    parquet = hf_hub_download(
        DATASET, VALIDATION, revision=REVISION, repo_type="dataset"
    )
    encode = import_module(f"{model_package}.{args.model}.infer").load_encoder()
    rows = []
    for sample in pq.read_table(parquet).to_pylist():
        seed = 42 + sample["idx"]
        a = encode(sample["sentence1"], seed)
        b = encode(sample["sentence2"], seed)
        norm = float(np.linalg.norm(a) * np.linalg.norm(b))
        cosine = float(np.dot(a, b) / norm) if norm else float("nan")
        rows.append(
            {
                "idx": sample["idx"],
                "seed": seed,
                "gold_sts_score": sample["label"],
                "cosine_similarity": cosine,
            }
        )

    metrics = score(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = json.dumps(metrics, indent=2, allow_nan=False)
    (args.output_dir / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
