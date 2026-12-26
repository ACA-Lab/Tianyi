"""Score median-aligned depth in the NYUv2 Eigen crop."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.dsine_nyuv2.data import frames
from evaluation.nyuv2 import labeled_frames
from tianyi.models.da3_base.infer import load_model, predict


def depth_metrics(prediction, target):
    image = Image.fromarray(prediction).resize((640, 480), Image.Resampling.BILINEAR)
    pred = np.asarray(image, dtype=np.float64)[45:471, 41:601]
    ref = np.asarray(target, dtype=np.float64)[45:471, 41:601]
    valid = np.isfinite(ref) & (ref >= 0.1) & (ref <= 10)
    pred, ref = pred[valid], ref[valid]
    scale = np.median(ref) / np.median(pred)
    pred = pred * scale
    return {
        "median_scale": float(scale),
        "absrel": float(np.mean(np.abs(pred - ref) / ref)),
        "rmse_m": float(np.sqrt(np.mean((pred - ref) ** 2))),
        "delta1": float(np.mean(np.maximum(pred / ref, ref / pred) < 1.25)),
    }


def main(loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["da3_base"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = loader()
    scores = []
    with (
        labeled_frames() as dataset,
        (args.output_dir / "frames.jsonl").open("w") as log,
    ):
        for index, (image,) in frames("rgb"):
            prediction = predict(model, str(image))
            np.save(args.output_dir / f"{index:06d}_depth.npy", prediction)
            target = dataset["depths"][index].T
            row = depth_metrics(prediction, target)
            log.write(json.dumps({"mat_index": index, **row}) + "\n")
            scores.append(row)
    means = {
        key: float(np.mean([row[key] for row in scores]))
        for key in ("absrel", "rmse_m", "delta1")
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(means, indent=2) + "\n")
    print(json.dumps(means))


if __name__ == "__main__":
    main()
