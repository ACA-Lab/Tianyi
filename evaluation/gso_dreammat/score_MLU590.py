"""DINOv2-large retrieval with four reference views per object."""

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import Dinov2Model

from evaluation.ominicontrol_gso30.evaluate import DINO_REVISION, preprocess, summarize


@torch.inference_mode()
def embed(model, paths):
    rows = []
    for start in range(0, len(paths), 24):
        pixels = torch.stack([preprocess(path) for path in paths[start : start + 24]])
        features = model(pixel_values=pixels).last_hidden_state[:, 0].float()
        rows.append(F.normalize(features, p=2, dim=1))
    return torch.cat(rows)


def main():
    work = Path("/outputs")
    root = Path(os.environ["HF_HOME"]) / "tianyi/dreammat/gallery"
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    gallery = [
        root / f"object_{pos:03d}" / f"{view}.png"
        for pos in range(len(fixtures))
        for view in range(4)
    ]
    torch.set_num_threads(8)
    weights = snapshot_download(
        "facebook/dinov2-large",
        revision=DINO_REVISION,
        allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"],
    )
    model = Dinov2Model.from_pretrained(
        weights, use_safetensors=True, local_files_only=True
    ).eval()
    references = embed(model, gallery, batch_size=24).reshape(len(fixtures), 4, -1)
    queries = embed(
        model,
        [work / f"generated_{position:03d}.png" for position in range(len(fixtures))],
        batch_size=24,
    )
    object_ids = [fixture["id"] for fixture in fixtures]
    rows = []
    for target, query in zip(object_ids, queries, strict=True):
        scores = {
            object_id: float((query @ features.T).max())
            for object_id, features in zip(object_ids, references, strict=True)
        }
        rank = sorted(scores, key=scores.get, reverse=True).index(target) + 1
        rows.append(
            {
                "object_id": target,
                "rank": rank,
                "reciprocal_rank": 1 / rank,
                "identity_margin": scores[target]
                - max(value for key, value in scores.items() if key != target),
                "scores_by_object_id": scores,
            }
        )
    metrics = {**summarize(rows), "gallery_views": len(gallery), "per_query": rows}

    (work / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
