"""Generate and score four novel views for each of ten GSO objects."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluation.gso_registered_data import rendering_archive, save_checked

FIXTURES = Path(__file__).with_name("fixtures.json")


def score_view(predicted, target):
    with Image.open(target) as image:
        reference = (
            np.asarray(image.convert("RGB").resize((256, 256)), dtype=np.float32) / 255
        )
    prediction = np.asarray(predicted, dtype=np.float32) / 255
    mse = float(np.mean((prediction - reference) ** 2))
    psnr = -10 * math.log10(mse) if mse else math.inf
    x, y = prediction.astype(np.float64), reference.astype(np.float64)
    mx, my = x.mean(axis=(0, 1)), y.mean(axis=(0, 1))
    vx, vy = x.var(axis=(0, 1)), y.var(axis=(0, 1))
    covariance = ((x - mx) * (y - my)).mean(axis=(0, 1))
    c1, c2 = 0.01**2, 0.03**2
    similarity = (2 * mx * my + c1) * (2 * covariance + c2)
    similarity /= (mx * mx + my * my + c1) * (vx + vy + c2)
    return {"psnr_db": psnr, "global_ssim": float(similarity.mean())}


def evaluate(pipeline, output, calibrated):
    model = pipeline.load_model(seed=pipeline.DEFAULT_SEED)
    rows = []
    with ZipFile(rendering_archive()) as archive:
        for row in json.loads(FIXTURES.read_text()):
            folder = output / row["id"]
            folder.mkdir(parents=True, exist_ok=True)
            views = [folder / "input.png"] + [
                folder / f"target_{i:02d}.png" for i in range(1, 5)
            ]
            for path, member, digest in zip(
                views, row["members"], row["sha256"], strict=True
            ):
                save_checked(path, archive.read(member), digest)
            cameras = [(0, az, pipeline.NOMINAL_DISTANCE) for az in (0, 90, 180, 270)]
            if calibrated:
                cameras = [
                    (cam["elevation_deg"], cam["azimuth_deg"], cam["distance_delta"])
                    for cam in row["relative_camera"]
                ]
            predictions = pipeline.generate_views(model, views[0], cameras)
            scores = []
            for index, (prediction, target) in enumerate(
                zip(predictions, views[1:], strict=True), start=1
            ):
                prediction.save(folder / f"pred_{index:02d}.png")
                scores.append(score_view(prediction, target))
            rows.append(
                {
                    "object": row["id"],
                    "views": scores,
                    **{
                        key: float(np.mean([r[key] for r in scores]))
                        for key in scores[0]
                    },
                }
            )
    return {
        "camera": "calibrated" if calibrated else "nominal",
        "mean_psnr_db": float(np.mean([r["psnr_db"] for r in rows])),
        "mean_global_ssim": float(np.mean([r["global_ssim"] for r in rows])),
        "objects": rows,
    }


def main(model_package="tianyi.models", models=("zero123", "stable_zero123")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=models, default="zero123")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or Path("/outputs") / f"gso_{args.model}"
    pipeline = import_module(f"{model_package}.{args.model}.infer")
    metrics = evaluate(pipeline, output, args.calibrated)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
