"""Rank each flower against the other 25 photographs."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from evaluation.inaturalist_photos import load_photos


def same_taxon_ranks(similarity, taxa):
    np.fill_diagonal(similarity, -np.inf)
    order = np.argsort(-similarity, axis=1, kind="stable")
    ranks = []
    for i, row in enumerate(order):
        positive = next(
            j for j, taxon in enumerate(taxa) if j != i and taxon == taxa[i]
        )
        rank = int(np.flatnonzero(row == positive)[0]) + 1
        ranks.append(
            {"query": i, "positive": positive, "rank": rank, "top5": row[:5].tolist()}
        )
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--platform", choices=("a100", "muxic500"), default="a100")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows, paths = load_photos(
        Path(__file__).with_name("photos.jsonl"), args.output_dir / "photos"
    )
    models = {"a100": "tianyi.models", "muxic500": "tianyi.platforms.MUXI_C500"}
    embeddings = import_module(f"{models[args.platform]}.{args.model}.infer").encode(
        paths
    )
    ranks = same_taxon_ranks(
        embeddings @ embeddings.T, [row["taxon_id"] for row in rows]
    )
    positions = np.array([row["rank"] for row in ranks])
    metrics = {
        "recall_at_1": float(np.mean(positions <= 1)),
        "recall_at_5": float(np.mean(positions <= 5)),
        "mean_reciprocal_rank": float(np.mean(1 / positions)),
    }
    np.save(args.output_dir / "embeddings.npy", embeddings)
    (args.output_dir / "ranks.json").write_text(json.dumps(ranks, indent=2) + "\n")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
