"""Score MotionCrafter point-map depth against public Sintel disparity."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

DATASET = {
    "repo_id": "Alexhe101/sintel_eval",
    "repo_type": "dataset",
    "revision": "0ee52dd22e536edf84a67be2b85f5a7762f00458",
    "allow_patterns": [
        "rgb/sintel/alley_1_rgb_left.mp4",
        "disp/sintel/alley_1_disparity.npz",
    ],
}


def score(prediction, disparity):
    height, width = prediction.shape[1:3]
    original_height, original_width = disparity.shape[1:]
    scale = max(height / original_height, width / original_width)
    resized_h, resized_w = int(original_height * scale), int(original_width * scale)
    y, x = (resized_h - height) // 2, (resized_w - width) // 2
    rows = []
    for position, frame in enumerate(prediction):
        resized = Image.fromarray(disparity[position]).resize(
            (resized_w, resized_h), Image.Resampling.BILINEAR
        )
        cropped = (
            np.asarray(resized, dtype=np.float32)[y : y + height, x : x + width] * scale
        )
        target = 1 / np.maximum(cropped.ravel(), 1e-6)
        depth = frame[:, :, 2].ravel()
        design = np.stack([depth, np.ones_like(depth)], axis=1)
        a, b = np.linalg.lstsq(design, target, rcond=None)[0]
        error = a * depth + b - target
        rows.append(
            {
                "frame": position,
                "fit_scale": float(a),
                "fit_offset": float(b),
                "pearson": float(np.corrcoef(depth, target)[0, 1]),
                "scale_shift_rmse": float(np.sqrt(np.mean(error**2))),
            }
        )
    return rows


def main(model_package="tianyi.models"):
    from diffusers.training_utils import set_seed

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["motioncrafter"])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    inference = import_module(f"{model_package}.{args.model}.infer")
    dataset = Path(snapshot_download(**DATASET))
    output = args.output_dir / "alley_1_point_map.npz"
    set_seed(42)
    inference.reconstruct(
        inference.load_model(), dataset / DATASET["allow_patterns"][0], output
    )
    with np.load(dataset / DATASET["allow_patterns"][1]) as data:
        disparity = data["disparity"][:8, 0]
    with np.load(output) as data:
        prediction = data["point_map"].astype(np.float32)
        valid_fraction = float(data["valid_mask"].mean())
    if len(prediction) != 8:
        raise ValueError(f"Expected eight predicted frames, got {len(prediction)}")
    frames = score(prediction, disparity)
    metrics = {
        "metric": "Sintel alley_1 8-frame scale-shift RMSE (inverse-disparity units)",
        "mean_scale_shift_rmse": float(
            np.mean([r["scale_shift_rmse"] for r in frames])
        ),
        "mean_pearson": float(np.mean([r["pearson"] for r in frames])),
        "valid_mask_fraction": valid_fraction,
        "frames": frames,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
