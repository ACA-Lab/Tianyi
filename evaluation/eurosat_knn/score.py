"""Classify 100 land-cover images by their nearest EuroSAT support embeddings."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.hub import download_url_to_file, get_dir

CLASSES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
SPLIT_KEY = b"M000328-EuroSAT-RGB-v2-20261111\0"
URL = "https://zenodo.org/api/records/7711810/files/EuroSAT_RGB.zip/content"


def download_mirror(archive):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    with NamedTemporaryFile(dir=archive.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with ZipFile(temporary, "w") as z:
            for split in ("train", "validation", "test"):
                parquet = hf_hub_download(
                    "giswqs/EuroSAT_RGB",
                    f"data/{split}-00000-of-00001.parquet",
                    revision="48a5cd8d38af07dce644e81154e7879af38f9760",
                    repo_type="dataset",
                )
                for batch in pq.ParquetFile(parquet).iter_batches(
                    columns=["filename", "image"]
                ):
                    for row in batch.to_pylist():
                        name = row["filename"].removeprefix("EuroSAT_RGB/")
                        z.writestr(f"EuroSAT_RGB/{name}", row["image"]["bytes"])
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)


def split_files(names):
    support, query = [], []
    for label, name in enumerate(CLASSES):
        group = [
            n
            for n in names
            if Path(n).parent.name == name and n.lower().endswith((".jpg", ".jpeg"))
        ]
        group.sort(key=lambda n: hashlib.sha256(SPLIT_KEY + n.encode()).digest())
        support.extend((n, label) for n in sorted(group[:10]))
        query.extend((n, label) for n in sorted(group[10:20]))
    return support, query


def classify(support_features, support_labels, query_features):
    similarities = query_features @ support_features.T
    nearest = np.argsort(-similarities, axis=1, kind="stable")[:, :10]
    results = []
    for scores, indices in zip(similarities, nearest):
        labels = support_labels[indices]
        votes = np.bincount(labels, minlength=len(CLASSES))
        totals = np.bincount(labels, weights=scores[indices], minlength=len(CLASSES))
        winner = min(range(len(CLASSES)), key=lambda c: (-votes[c], -totals[c], c))
        results.append((winner, indices.tolist(), scores[indices].tolist()))
    return results


def score_groups(model_name, directory, archive, support, groups, device):
    torch.set_num_threads(4)
    infer = import_module(f"tianyi.models.{model_name}.infer")
    processor, model = infer.load(directory, device)
    with ZipFile(archive) as z:

        def embeddings(records):
            batches = []
            for start in range(0, len(records), 16):
                images = [
                    Image.open(BytesIO(z.read(name))).convert("RGB")
                    for name, _ in records[start : start + 16]
                ]
                batches.append(infer.encode(processor, model, images))
            return np.concatenate(batches)

        support_features = embeddings(support)
        support_labels = np.array([label for _, label in support])
        rows = []
        for queries in groups:
            scores = classify(support_features, support_labels, embeddings(queries))
            rows.extend(
                {
                    "query": name,
                    "label": label,
                    "prediction": pred,
                    "neighbors": [support[i][0] for i in indices],
                    "cosine": cosine,
                }
                for (name, label), (pred, indices, cosine) in zip(
                    queries, scores, strict=True
                )
            )
    return rows


def main(device=None, *, reload_support=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--devices", type=int, choices=(1, 5), default=5)
    parser.add_argument("--dataset-mirror", action="store_true")
    args = parser.parse_args()
    name = "EuroSAT_RGB_hf.zip" if args.dataset_mirror else "EuroSAT_RGB.zip"
    archive = Path(get_dir()) / "datasets" / name
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        if args.dataset_mirror:
            download_mirror(archive)
        else:
            download_url_to_file(
                URL,
                str(archive),
                hash_prefix="b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90",
            )
    with ZipFile(archive) as z:
        support, query = split_files(z.namelist())
    directory = import_module(f"tianyi.models.{args.model}.infer").checkpoint()
    groups = [query[start : start + 20] for start in range(0, len(query), 20)]
    if reload_support:
        rows = []
        for group in groups:
            rows.extend(
                score_groups(args.model, directory, archive, support, [group], device)
            )
    elif device is not None or args.devices == 1:
        rows = score_groups(
            args.model, directory, archive, support, groups, device or "cuda:0"
        )
    else:
        with ProcessPoolExecutor(
            max_workers=5, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs = [
                pool.submit(
                    score_groups,
                    args.model,
                    directory,
                    archive,
                    support,
                    [group],
                    f"cuda:{gpu}",
                )
                for gpu, group in enumerate(groups)
            ]
            rows = [row for job in jobs for row in job.result()]
    per_class = {
        name: sum(r["label"] == i and r["prediction"] == i for r in rows) / 10
        for i, name in enumerate(CLASSES)
    }
    correct = sum(r["label"] == r["prediction"] for r in rows)
    metrics = {
        "correct": correct,
        "queries": len(rows),
        "top1_accuracy": correct / len(rows),
        "macro_accuracy": sum(per_class.values()) / len(CLASSES),
        "per_class_accuracy": per_class,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_query.jsonl").open("w") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
