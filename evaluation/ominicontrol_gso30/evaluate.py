"""Prepare the GSO-30 subject fixtures and score object identity with DINOv2-large."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

FIXTURES = Path(__file__).with_name("fixtures.json")
DINO_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def view_path(work_dir, object_id, view):
    return work_dir / object_id / f"{view:06d}.png"


def prepare(work_dir, fixtures):
    import gdown

    from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL

    cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch")) / "gso"
    cache.mkdir(parents=True, exist_ok=True)
    download = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash=f"sha256:{GSO_SHA256}",
    )
    requests = []
    with ZipFile(download) as archive:
        for position, obj in enumerate(fixtures["objects"]):
            object_id = obj["id"]
            views = [0, *fixtures["gallery_views"]]
            hashes = [obj["source_sha256"], *obj["gallery_sha256"]]
            (work_dir / object_id).mkdir(parents=True, exist_ok=True)
            for view, sha256 in zip(views, hashes, strict=True):
                image = archive.read(
                    f"google_scanned_objects/{object_id}/rgb/{view:06d}.png"
                )
                if hashlib.sha256(image).hexdigest() != sha256:
                    raise ValueError(
                        f"Unexpected archive bytes for {object_id}, view {view}."
                    )
                view_path(work_dir, object_id, view).write_bytes(image)
            requests.append(
                {
                    "image": str(view_path(work_dir, object_id, 0)),
                    "prompt": fixtures["prompt"],
                    "seed": 42 + position,
                    "output": str(work_dir / f"generated_{position:03d}.png"),
                }
            )
    midpoint = len(requests) // 2
    for index, shard in enumerate((requests[:midpoint], requests[midpoint:])):
        (work_dir / f"requests_{index}.json").write_text(
            json.dumps(shard, indent=2) + "\n"
        )


def preprocess(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    scale = 256 / min(image.size)
    width, height = (round(side * scale) for side in image.size)
    image = image.resize((width, height), Image.Resampling.BICUBIC)
    left, top = (width - 224) // 2, (height - 224) // 2
    image = image.crop((left, top, left + 224, top + 224))
    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


@torch.inference_mode()
def embed(model, paths, device="cpu", batch_size=32):
    rows = []
    for start in range(0, len(paths), batch_size):
        pixels = torch.stack(
            [preprocess(path) for path in paths[start : start + batch_size]]
        )
        features = model(pixel_values=pixels.to(device)).last_hidden_state[:, 0].float()
        rows.append(F.normalize(features, p=2, dim=1).cpu())
    return torch.cat(rows)


def rank_query(target, scores):
    ranked = sorted(sorted(scores), key=scores.get, reverse=True)
    rank = ranked.index(target) + 1
    correct = scores[target]
    other = max(value for key, value in scores.items() if key != target)
    return {
        "object_id": target,
        "rank": rank,
        "reciprocal_rank": 1 / rank,
        "identity_margin": correct - other,
        "scores_by_object_id": scores,
    }


def summarize(rows):
    return {
        "queries": len(rows),
        "top1_accuracy": mean(row["rank"] == 1 for row in rows),
        "mrr": mean(row["reciprocal_rank"] for row in rows),
        "mean_identity_margin": mean(row["identity_margin"] for row in rows),
    }


def load_dino():
    from huggingface_hub import snapshot_download
    from transformers import Dinov2Model

    weights = snapshot_download(
        "facebook/dinov2-large",
        revision=DINO_REVISION,
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
    )
    return Dinov2Model.from_pretrained(
        weights, use_safetensors=True, local_files_only=True
    ).eval()


def score(work_dir, fixtures, gallery_device="cpu"):
    torch.set_num_threads(8)
    model = load_dino()
    object_ids = [obj["id"] for obj in fixtures["objects"]]
    views = fixtures["gallery_views"]
    gallery_paths = [
        view_path(work_dir, object_id, view)
        for object_id in object_ids
        for view in views
    ]
    queries = embed(
        model, [work_dir / f"generated_{pos:03d}.png" for pos in range(len(object_ids))]
    )
    gallery = F.normalize(
        embed(model.to(gallery_device), gallery_paths, gallery_device), p=2, dim=1
    )
    gallery = gallery.reshape(len(object_ids), len(views), -1)
    rows = []
    for target, query in zip(object_ids, queries, strict=True):
        scores = {
            object_id: float((query @ features.T).max())
            for object_id, features in zip(object_ids, gallery, strict=True)
        }
        rows.append(rank_query(target, scores))
    return {
        **summarize(rows),
        "gallery_objects": len(object_ids),
        "gallery_views": len(gallery_paths),
        "per_query": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    fixtures = json.loads(FIXTURES.read_text())
    if args.command == "prepare":
        prepare(args.work_dir, fixtures)
    else:
        result = score(args.work_dir, fixtures)
        (args.work_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps({k: v for k, v in result.items() if k != "per_query"}, indent=2)
        )


if __name__ == "__main__":
    main()
