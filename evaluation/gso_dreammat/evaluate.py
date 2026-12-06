import argparse
import json
from pathlib import Path

import torch

from evaluation.gso_dreammat.prepare import (
    load_fixtures,
    prepare_gallery,
    render_controls,
)
from evaluation.ominicontrol_gso30.evaluate import embed, load_dino, summarize


def score(work, fixtures, gallery):
    torch.set_num_threads(8)
    model = load_dino()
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
    return {**summarize(rows), "gallery_views": len(gallery), "per_query": rows}


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DreamMat object identity on the frozen GSO subset."
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--score-only", action="store_true", help="Score existing generated images."
    )
    args = parser.parse_args()

    work = args.work_dir.resolve()
    fixtures = load_fixtures()
    gallery = prepare_gallery(work, fixtures)
    if not args.score_only:
        from tianyi.models.dreammat.infer import generate, load_pipeline

        render_controls(work, fixtures)
        pipeline = load_pipeline()
        for position, fixture in enumerate(fixtures):
            label = fixture["label"].replace("_", " ")
            prompt = f"Photorealistic studio product rendering of {label}, neutral background, soft studio lighting."
            result = generate(
                pipeline,
                work / "controls" / f"object_{position:03d}",
                prompt,
                42 + position,
            )
            result.save(work / f"generated_{position:03d}.png")
        del pipeline

    metrics = score(work, fixtures, gallery)
    (work / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {name: value for name, value in metrics.items() if name != "per_query"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
