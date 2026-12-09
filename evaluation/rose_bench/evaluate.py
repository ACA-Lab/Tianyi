import argparse
import csv
import json
import math
from itertools import islice
from pathlib import Path
from statistics import fmean

import cv2
import lpips
import numpy as np
import torch
from huggingface_hub import snapshot_download
from skimage.metrics import structural_similarity

DATASET_REVISION = "94159b52c62c914dbf86ab6be4cbae6039cae9aa"
CATEGORY_COUNTS = {
    "common": 8,
    "light_source": 10,
    "mirror": 11,
    "reflection": 11,
    "shadow": 12,
    "transcluent": 8,
}
SIZE = (720, 480)
FIRST_FRAME = 36
FRAME_COUNT = 17
METRICS = ("psnr_db", "ssim", "lpips_alex")


def read_frames(capture):
    while True:
        ok, frame = capture.read()
        if not ok:
            return
        yield frame


def prepare_clip(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS) or 15
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"FFV1"), fps, SIZE)
    try:
        frames = list(
            islice(read_frames(capture), FIRST_FRAME, FIRST_FRAME + FRAME_COUNT)
        )
        if len(frames) != FRAME_COUNT or not writer.isOpened():
            raise ValueError(
                f"Cannot prepare the {FRAME_COUNT}-frame window from {source}"
            )
        for frame in frames:
            writer.write(cv2.resize(frame, SIZE))
    finally:
        capture.release()
        writer.release()
    return output


def read_rgb(path):
    capture = cv2.VideoCapture(str(path))
    try:
        frames = [
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in read_frames(capture)
        ]
    finally:
        capture.release()
    if len(frames) != FRAME_COUNT or any(
        frame.shape != (*SIZE[::-1], 3) for frame in frames
    ):
        raise ValueError(
            f"Expected {FRAME_COUNT} frames at {SIZE[0]} by {SIZE[1]} in {path}"
        )
    return frames


def alexnet_input(frame, device):
    return (
        torch.from_numpy(frame).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255
    )


def mean_scores(rows):
    return {name: fmean(row[name] for row in rows) for name in METRICS}


@torch.no_grad()
def score_clip(prediction, reference, metric, device):
    for index, (pred, ref) in enumerate(
        zip(read_rgb(prediction), read_rgb(reference), strict=True)
    ):
        mse = float(np.mean((pred.astype(np.float32) - ref.astype(np.float32)) ** 2))
        yield {
            "frame_in_clip": index,
            "source_frame": FIRST_FRAME + index,
            "psnr_db": 20 * math.log10(255 / math.sqrt(mse)) if mse else math.inf,
            "ssim": float(
                structural_similarity(ref, pred, data_range=255, channel_axis=2)
            ),
            "lpips_alex": float(
                metric(
                    alexnet_input(pred, device),
                    alexnet_input(ref, device),
                    normalize=True,
                ).item()
            ),
        }


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(work_dir, score_only, device, *, inference=None):
    ids = [
        (category, f"example-{i}")
        for category, count in CATEGORY_COUNTS.items()
        for i in range(1, count + 1)
    ]
    roles = ["Edited"] if score_only else ["Unedited", "Masked", "Edited"]
    paths = [
        f"Benchmark/{category}/{role}/{name}.mp4"
        for category, name in ids
        for role in roles
    ]
    data = Path(
        snapshot_download(
            "Kunbyte/ROSE-Dataset",
            repo_type="dataset",
            revision=DATASET_REVISION,
            allow_patterns=paths,
        )
    )
    if not score_only:
        if inference is None:
            from tianyi.models.rose.infer import generate, load_pipeline

            inference = load_pipeline, generate
        load_pipeline, generate = inference
        pipeline = load_pipeline()

    metric = lpips.LPIPS(net="alex", pretrained=True, version="0.1").to(device).eval()
    per_frame = []
    per_sample = []
    for position, (category, name) in enumerate(ids):
        clips = {}
        for role in roles:
            source = data / "Benchmark" / category / role / f"{name}.mp4"
            clips[role] = prepare_clip(
                source, work_dir / "clips" / category / role / f"{name}.mkv"
            )
        prediction = work_dir / "generated" / category / f"{name}.mp4"
        seed = 42 + position
        if not score_only:
            generate(
                pipeline, clips["Unedited"], clips["Masked"], prediction, seed=seed
            )
        sample = {"sample_id": f"{category}/{name}", "category": category, "seed": seed}
        scores = [
            {**sample, **row}
            for row in score_clip(prediction, clips["Edited"], metric, device)
        ]
        per_frame.extend(scores)
        per_sample.append(
            {**sample, "evaluated_frames": len(scores), **mean_scores(scores)}
        )
    summary = {
        "dataset_revision": DATASET_REVISION,
        "total_triplets": len(per_sample),
        "total_evaluated_frames": len(per_frame),
        "global": mean_scores(per_sample),
        "by_category": {
            category: {
                "count": count,
                **mean_scores(
                    [row for row in per_sample if row["category"] == category]
                ),
            }
            for category, count in CATEGORY_COUNTS.items()
        },
    }
    write_csv(work_dir / "per_sample.csv", per_sample)
    write_csv(work_dir / "per_frame.csv", per_frame)
    (work_dir / "evaluation_results.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the 60 paired ROSE-Bench videos."
    )
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    evaluate(args.work_dir, args.score_only, args.device)


if __name__ == "__main__":
    main()
