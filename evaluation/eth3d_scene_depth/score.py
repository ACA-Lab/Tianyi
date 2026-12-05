"""Measure ETH3D depth error with one median scale per scene."""

import argparse
import json
import random
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from evaluation.eth3d_scene_depth.data import scenes


def scene_scores(depths, references):
    overlap = [
        np.isfinite(ref) & (ref > 0) & np.isfinite(pred) & (pred > 0)
        for pred, ref in zip(depths, references, strict=True)
    ]
    ratios = [
        ref[mask] / pred[mask]
        for ref, pred, mask in zip(references, depths, overlap, strict=True)
    ]
    scale = float(np.median(np.concatenate(ratios)))
    rows = []
    for pred, ref, mask in zip(depths, references, overlap, strict=True):
        valid = int(np.count_nonzero(np.isfinite(ref) & (ref > 0)))
        scored = int(mask.sum())
        if scored < 1000:
            raise ValueError(f"Only {scored} valid pixels overlap")
        raw, target = pred[mask], ref[mask]
        aligned = raw * scale
        rows.append(
            {
                "absrel": float(np.mean(np.abs(aligned - target) / target)),
                "absrel_unscaled": float(np.mean(np.abs(raw - target) / target)),
                "delta1": float(
                    np.mean(np.maximum(aligned / target, target / aligned) < 1.25)
                ),
                "scene_median_scale": scale,
                "scored_pixels": scored,
                "valid_gt_pixels": valid,
                "coverage": scored / valid,
            }
        )
    return rows


def crop_depth(target, longest_side, patch_size):
    height, width = target.shape
    size = [round(side * longest_side / max(height, width)) for side in (height, width)]
    resized = torch.nn.functional.interpolate(
        torch.from_numpy(target)[None, None], size=size, mode="nearest"
    )[0, 0].numpy()
    height, width = (side // patch_size * patch_size for side in size)
    top, left = (size[0] - height) // 2, (size[1] - width) // 2
    return resized[top : top + height, left : left + width]


def run(inference, output_dir, *, crop=None):
    torch.set_num_threads(4)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = inference.load_model()
    results = []
    with (output_dir / "views.jsonl").open("w") as log:
        for scene, views in scenes(output_dir / "inputs"):
            paths, targets = zip(*views, strict=True)
            arrays = inference.infer_scene(model, paths)
            np.savez_compressed(output_dir / f"{scene}.npz", **arrays)
            if crop:
                targets = [crop_depth(target, **crop) for target in targets]
            scores = scene_scores(inference.depth_maps(arrays), targets)
            for path, score in zip(paths, scores, strict=True):
                log.write(
                    json.dumps({"scene": scene, "image": path.name, **score}) + "\n"
                )
            results.extend(scores)
    means = {
        key: float(np.mean([r[key] for r in results]))
        for key in ("absrel", "absrel_unscaled", "delta1")
    }
    (output_dir / "metrics.json").write_text(json.dumps(means, indent=2) + "\n")
    print(json.dumps(means))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inference = import_module(f"tianyi.models.{args.model}.infer")
    config = json.loads(Path(inference.__file__).with_name("config.json").read_text())
    run(inference, args.output_dir, crop=config.get("eth3d_depth_crop"))


if __name__ == "__main__":
    main()
