"""Evaluate the five approximate GSO orbit views used for Hi3D on A100."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from evaluation.gso_registered_data import rendering_archive, save_checked

FIXTURES = Path(__file__).with_name("fixtures.json")
GSO = Path(__file__).parents[1] / "gso_zero123/fixtures.json"
RESOLUTION = (256, 256)


def prepare(output):
    gso = json.loads(GSO.read_text())
    fixtures = json.loads(FIXTURES.read_text())
    with ZipFile(rendering_archive()) as archive:
        for row in fixtures:
            views = gso[row["position"]]
            sample = output / f"{row['position']:03d}"
            sample.mkdir(parents=True, exist_ok=True)
            for view, filename in [(0, "input.png")] + [
                (item["target"], f"target_{item['target']:02d}.png")
                for item in row["views"]
            ]:
                save_checked(
                    sample / filename,
                    archive.read(views["members"][view]),
                    views["sha256"][view],
                )
    return fixtures


def read_frames(video):
    stream = cv2.VideoCapture(str(video))
    frames = []
    try:
        while True:
            valid, frame = stream.read()
            if not valid:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        stream.release()
    if len(frames) != 16:
        raise ValueError(f"Expected 16 frames in {video}, got {len(frames)}")
    return frames


def rgb256(image):
    resized = image.resize(RESOLUTION, Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float32) / 255


def score(fixtures, inputs, predictions):
    results = []
    for row in fixtures:
        key = f"{row['position']:03d}"
        frames = read_frames(predictions / key / "second.mp4")
        for view in row["views"]:
            predicted = rgb256(Image.fromarray(frames[view["frame"]]))
            target = inputs / key / f"target_{view['target']:02d}.png"
            with Image.open(target) as source:
                reference = rgb256(source.convert("RGB"))
            mse = float(np.square(predicted - reference).mean())
            psnr = -10 * math.log10(mse) if mse else math.inf
            ssim = structural_similarity(
                predicted, reference, channel_axis=2, data_range=1.0
            )
            if not math.isfinite(psnr) or not math.isfinite(ssim):
                raise ValueError(f"Non-finite score for {target}")
            results.append(
                {
                    "position": row["position"],
                    **view,
                    "psnr_db": psnr,
                    "ssim": float(ssim),
                }
            )
    return {
        "sample_count": len(results),
        "psnr_db": float(np.mean([row["psnr_db"] for row in results])),
        "ssim": float(np.mean([row["ssim"] for row in results])),
        "views": results,
    }


def main(*, device="cuda", noise_factory=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Score existing second-stage videos"
    )
    args = parser.parse_args()

    output = args.output_dir
    inputs = output / "inputs"
    fixtures = prepare(inputs)
    if args.predictions is None:
        from tianyi.models.hi3d.infer import generate

        predictions = output / "predictions"
        generate(
            [
                (
                    inputs / f"{row['position']:03d}/input.png",
                    predictions / f"{row['position']:03d}",
                    row["elevation"],
                    row["seed"],
                )
                for row in fixtures
            ],
            device=device,
            noise_factory=noise_factory,
        )
    else:
        predictions = args.predictions
    metrics = json.dumps(score(fixtures, inputs, predictions), indent=2)
    (output / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
