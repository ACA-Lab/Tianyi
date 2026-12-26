"""Compute bidirectional Recall@1 and Recall@5 for paired flowers and scientific names."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from evaluation.inaturalist_photos import load_photos


def recall(scores, ties):
    positive = scores.diagonal()[:, None]
    better = (scores > positive).sum(axis=1)
    equal = (scores == positive).sum(axis=1)
    if ties == "stable":
        order = np.argsort(-scores, axis=1, kind="stable")
        rank = (order == np.arange(len(scores))[:, None]).argmax(axis=1) + 1
        return {f"recall_at_{k}": float((rank <= k).mean()) for k in (1, 5)}
    return {
        f"recall_at_{k}": float(np.clip((k - better) / equal, 0, 1).mean())
        for k in (1, 5)
    }


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = Path(__file__).resolve().parents[2] / "tianyi/models" / args.model
    protocol = json.loads((model / "inaturalist.json").read_text())
    rows, paths = load_photos(
        Path(__file__).with_name("photos.jsonl"), args.output_dir / "photos"
    )
    prompts = [
        protocol["prompt"].format(taxon_name=item["taxon_name"]) for item in rows
    ]
    scores = infer.similarity(paths, prompts)
    metrics = {
        "image_to_text": recall(scores, protocol["ties"]),
        "text_to_image": recall(scores.T, protocol["ties"]),
        "ties": protocol["ties"],
    }
    np.save(args.output_dir / "logits.npy", scores)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
