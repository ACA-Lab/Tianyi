"""Classify 1,000 MNIST query images by nearest support CLS embedding."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import MNIST

from tianyi.models.dino_features import cls_tokens


def select_indices(labels):
    return np.sort(
        np.concatenate([np.flatnonzero(labels == digit)[:100] for digit in range(10)])
    )


def embeddings(dataset, indices, encoder):
    features = []
    for start in range(0, len(indices), 32):
        images = [dataset[i][0].convert("RGB") for i in indices[start : start + 32]]
        features.append(cls_tokens(*encoder, images).cpu().numpy())
    return np.concatenate(features)


def nearest_neighbors(support, query):
    support = support / (np.linalg.norm(support, axis=1, keepdims=True) + 1e-12)
    query = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-12)
    similarities = query @ support.T
    nearest = np.argmax(similarities, axis=1)
    return nearest, similarities[np.arange(len(query)), nearest]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-package", default="tianyi.models")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    train = MNIST(args.output_dir / "data", train=True, download=True)
    test = MNIST(args.output_dir / "data", train=False, download=True)
    train_labels, test_labels = train.targets.numpy(), test.targets.numpy()
    support, query = select_indices(train_labels), select_indices(test_labels)
    encoder = import_module(f"{args.model_package}.{args.model}.infer").load_encoder()
    support_features = embeddings(train, support, encoder)
    query_features = embeddings(test, query, encoder)
    nearest, similarities = nearest_neighbors(support_features, query_features)
    predicted, truth = train_labels[support[nearest]], test_labels[query]
    correct = predicted == truth
    metrics = {
        "accuracy": float(correct.mean()),
        "correct": int(correct.sum()),
        "total": len(query),
        "per_class_accuracy": {
            str(i): float(correct[truth == i].mean()) for i in range(10)
        },
    }
    with (args.output_dir / "predictions.jsonl").open("w") as output:
        for i, index in enumerate(query):
            row = {
                "test_index": int(index),
                "train_index": int(support[nearest[i]]),
                "label": int(truth[i]),
                "prediction": int(predicted[i]),
                "cosine": float(similarities[i]),
            }
            output.write(json.dumps(row) + "\n")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
