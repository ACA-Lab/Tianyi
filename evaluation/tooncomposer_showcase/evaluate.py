import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

FIXTURE = Path(__file__).with_name("fixture.json")


def prepare(work_dir, fixture):
    inputs = work_dir / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    for name, digest in fixture["files"].items():
        path = inputs / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        with urlopen(f"{fixture['source']}/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected showcase image content for {name}")
        path.write_bytes(data)
    requests = [
        {
            "image": str(inputs / sample["image"]),
            "sketches": [
                (index, str(inputs / name)) for index, name in sample["sketches"]
            ],
            "prompt": sample["prompt"],
            "seed": sample["seed"],
            "num_frames": fixture["num_frames"],
            "output_dir": str(work_dir / sample["id"]),
        }
        for sample in fixture["samples"]
    ]
    (work_dir / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32)


def gray(image):
    return image[:, :, 0] * 0.299 + image[:, :, 1] * 0.587 + image[:, :, 2] * 0.114


def sobel_edges(image):
    p = np.pad(gray(image), 1, mode="edge")
    gx = (
        -p[:-2, :-2]
        + p[:-2, 2:]
        - 2 * p[1:-1, :-2]
        + 2 * p[1:-1, 2:]
        - p[2:, :-2]
        + p[2:, 2:]
    ) / 8.0
    gy = (
        -p[:-2, :-2]
        - 2 * p[:-2, 1:-1]
        - p[:-2, 2:]
        + p[2:, :-2]
        + 2 * p[2:, 1:-1]
        + p[2:, 2:]
    ) / 8.0
    return np.hypot(gx, gy) >= 35.0


def sketch_score(sketch, generated):
    target = gray(sketch) <= 230
    pred = sobel_edges(generated)
    near_target = maximum_filter(target, size=7, mode="constant", cval=0)
    near_pred = maximum_filter(pred, size=7, mode="constant", cval=0)
    precision = int((pred & near_target).sum()) / max(int(pred.sum()), 1)
    recall = int((target & near_pred).sum()) / max(int(target.sum()), 1)
    return {
        "edge_precision_tolerant": precision,
        "edge_recall_tolerant": recall,
        "edge_f1_tolerant": 2 * precision * recall / max(precision + recall, 1e-12),
    }


def start_score(source, generated):
    mse = float(np.mean((source - generated) ** 2))
    x, y = gray(source), gray(generated)
    mx, my = float(x.mean()), float(y.mean())
    vx, vy = float(x.var()), float(y.var())
    cov = float(((x - mx) * (y - my)).mean())
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return {
        "rgb_psnr_db": 10 * math.log10(255**2 / mse) if mse else math.inf,
        "global_ssim_luma": ((2 * mx * my + c1) * (2 * cov + c2))
        / ((mx * mx + my * my + c1) * (vx + vy + c2)),
    }


def score(work_dir, fixture):
    samples = []
    for sample in fixture["samples"]:
        directory = work_dir / sample["id"]
        start = start_score(
            rgb(directory / "processed_start.png"), rgb(directory / "frame_00.png")
        )
        keyframes = [
            {
                "frame": index,
                **sketch_score(
                    rgb(directory / f"processed_sketch_{index:02d}.png"),
                    rgb(directory / f"frame_{index:02d}.png"),
                ),
            }
            for index, _ in sample["sketches"]
        ]
        samples.append(
            {
                "sample_id": sample["id"],
                "identity": start,
                "sketch_keyframes": keyframes,
                "mean_sketch_edge_f1": float(
                    np.mean([frame["edge_f1_tolerant"] for frame in keyframes])
                ),
            }
        )
    return {
        "sample_count": len(samples),
        "sketch_keyframe_pairs": sum(
            len(sample["sketch_keyframes"]) for sample in samples
        ),
        "macro_mean_sketch_edge_f1": float(
            np.mean([sample["mean_sketch_edge_f1"] for sample in samples])
        ),
        "macro_mean_start_rgb_psnr_db": float(
            np.mean([sample["identity"]["rgb_psnr_db"] for sample in samples])
        ),
        "macro_mean_start_global_ssim_luma": float(
            np.mean([sample["identity"]["global_ssim_luma"] for sample in samples])
        ),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare or score the three ToonComposer showcase clips."
    )
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads(FIXTURE.read_text())
    if args.command == "prepare":
        prepare(args.work_dir, fixture)
    else:
        metrics = json.dumps(score(args.work_dir, fixture), indent=2, allow_nan=False)
        (args.work_dir / "metrics.json").write_text(metrics + "\n")
        print(metrics)


if __name__ == "__main__":
    main()
