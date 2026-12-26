"""Retrieve 500 human captions for 100 original COCO val2017 images."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

from evaluation.coco_images import coco_sources


def recalls(similarity, owners):
    scores = {}
    image_ids = torch.arange(similarity.shape[0])[:, None]
    for k in (1, 5, 10):
        captions = similarity.topk(k, dim=1).indices
        images = similarity.T.topk(k, dim=1).indices
        scores[f"image_to_text_R@{k}"] = (
            (owners[captions] == image_ids).any(dim=1).float().mean().item()
        )
        scores[f"text_to_image_R@{k}"] = (
            (images == owners[:, None]).any(dim=1).float().mean().item()
        )
    scores["mean_recall"] = sum(scores.values()) / len(scores)
    return scores


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata = hf_hub_download(
        repo_id="phiyodr/coco2017",
        repo_type="dataset",
        revision="036f3f8291db64d17faad9b09e59dd30bb65c4d7",
        filename="data/validation-00000-of-00001-e3c37e369512a3aa.parquet",
    )
    rows = (
        pq.read_table(metadata, columns=["image_id", "captions"])
        .slice(4000, 100)
        .to_pylist()
    )
    fixture = [
        json.loads(s)
        for s in Path(__file__).with_name("images.jsonl").read_text().splitlines()
    ]
    if [r["image_id"] for r in rows] != [r["image_id"] for r in fixture]:
        raise ValueError("Caption rows and the COCO image fixture differ")
    paths = [p for _, p in coco_sources(args.output_dir, fixture, split="val2017")]
    captions = [text for r in rows for text in r["captions"]]
    owners = torch.tensor([i for i, r in enumerate(rows) for _ in r["captions"]])
    infer = import_module(f"{model_package}.{args.model}.infer")
    torch.manual_seed(42)
    processor, model = infer.load()
    images = infer.encode_images(processor, model, paths)
    texts = infer.encode_text(processor, model, captions)
    similarities = images @ texts.T
    metrics = recalls(similarities, owners)
    torch.save(
        {
            "image_ids": [r["image_id"] for r in rows],
            "captions": captions,
            "similarities": similarities,
        },
        args.output_dir / "retrieval.pt",
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
