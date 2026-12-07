"""Estimate all 15 depth maps together, then score each ETH3D scene."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.eth3d_scene_depth.data import scenes
from evaluation.eth3d_scene_depth.score import scene_scores
from tianyi.models.streamvggt.infer import load_model, predict_depth


def score_sequence(depths, groups):
    rows = []
    offset = 0
    for scene, views in groups:
        targets = [target for _, target in views]
        chunk = depths[offset : offset + len(views)]
        stats = scene_scores(chunk, targets)
        for index, (record, target) in enumerate(zip(stats, targets, strict=True)):
            record["coverage"] = record["scored_pixels"] / int(
                np.isfinite(target).sum()
            )
            rows.append({"scene": scene, "index": index, **record})
        offset += len(views)
    return rows


def main(load=load_model, predict=predict_depth):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["streamvggt"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    groups = list(scenes(args.output_dir / "inputs"))
    paths = [path for _, views in groups for path, _ in views]
    depth = predict(load(), paths)
    np.savez_compressed(args.output_dir / "predictions.npz", depth=depth)
    rows = score_sequence(depth[0, ..., 0], groups)
    metrics = {
        name: float(np.mean([row[name] for row in rows]))
        for name in ("absrel", "absrel_unscaled", "delta1")
    }
    metrics["per_image"] = rows
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(
        json.dumps(
            {name: metrics[name] for name in ("absrel", "absrel_unscaled", "delta1")}
        )
    )


if __name__ == "__main__":
    main()
