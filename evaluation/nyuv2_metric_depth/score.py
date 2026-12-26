"""Score metric depth against raw Kinect depth on NYUv2."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import requests
import torch
from scipy.io import loadmat
from torch.nn import functional as F

from evaluation.nyuv2 import labeled_frames, rgb_frame
from tianyi.models.da3_nested_giant_large.infer import load_model, predict

SPLIT_URL = "https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat"


def depth_metrics(prediction, target):
    prediction = torch.from_numpy(prediction)[None, None]
    resized = F.interpolate(
        prediction, size=target.shape, mode="bilinear", align_corners=False
    )[0, 0].numpy()
    valid = np.isfinite(target) & (target >= 0.1) & (target <= 10)
    pred, ref = resized[valid].astype(np.float64), target[valid].astype(np.float64)
    return {
        "absrel": float(np.mean(np.abs(pred - ref) / ref)),
        "rmse_m": float(np.sqrt(np.mean((pred - ref) ** 2))),
        "delta1": float(np.mean(np.maximum(pred / ref, ref / pred) < 1.25)),
    }


def main(loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["da3_nested_giant_large"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    response = requests.get(SPLIT_URL, timeout=60)
    response.raise_for_status()
    indices = loadmat(io.BytesIO(response.content))["testNdxs"].ravel()[:100] - 1
    model = loader()
    scores = []
    with (
        labeled_frames() as dataset,
        (args.output_dir / "frames.jsonl").open("w") as log,
    ):
        for position, index in enumerate(indices):
            torch.manual_seed(42 + position)
            prediction = predict(model, rgb_frame(dataset, index))
            np.save(args.output_dir / f"{position:03d}.npy", prediction)
            target = dataset["rawDepths"][index].T.astype(np.float32)
            metrics = depth_metrics(prediction, target)
            log.write(
                json.dumps({"mat_index": int(index), "seed": 42 + position, **metrics})
                + "\n"
            )
            scores.append(metrics)
    means = {key: float(np.mean([row[key] for row in scores])) for key in scores[0]}
    (args.output_dir / "metrics.json").write_text(json.dumps(means, indent=2) + "\n")
    print(json.dumps(means))


if __name__ == "__main__":
    main()
