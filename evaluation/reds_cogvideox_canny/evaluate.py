"""Measure Canny edge fidelity on ten frozen REDS validation clips."""

import argparse
import csv
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

DATASET = "snah/REDS"
REVISION = "62dc25d16e6f43d2214f1b365023abda86f7a0ae"
REFERENCE = Path("val/val_sharp")
FIXTURES = Path(__file__).with_name("fixtures.json")
FRAME_COUNT = 49
SIZE = (720, 480)
THRESHOLDS = (100, 200)


def edge_map(image):
    width, height = image.size
    crop_width = int(height * 1.5)
    left = (width - crop_width) // 2
    rgb = image.convert("RGB").crop((left, 0, left + crop_width, height))
    rgb = np.asarray(rgb.resize(SIZE, Image.Resampling.LANCZOS))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, *THRESHOLDS)


def prepare(rows, controls):
    path = hf_hub_download(
        DATASET, "val_sharp.zip", repo_type="dataset", revision=REVISION
    )
    with ZipFile(path) as archive:
        for row in rows:
            sequence = row["sequence"]
            output = controls / sequence
            output.mkdir(parents=True, exist_ok=True)
            for index, expected in enumerate(row["original_sha256"]):
                member = (REFERENCE / sequence / f"{2 * index:08d}.png").as_posix()
                data = archive.read(member)
                if sha256(data).hexdigest() != expected:
                    raise ValueError(
                        f"REDS frame differs from the frozen fixture: {member}"
                    )
                with Image.open(BytesIO(data)) as image:
                    condition = edge_map(image)
                Image.fromarray(condition).save(output / f"{index:03d}.png")


def render(rows, controls, predictions, load):
    from tianyi.models.cogvideox_canny_controlnet.infer import (
        CONFIG,
        generate,
        load_pipeline,
    )

    config = json.loads(CONFIG.read_text())
    pipe = (load or load_pipeline)(config)
    for row in rows:
        sequence = row["sequence"]
        generate(
            pipe,
            controls / sequence,
            row["prompt"],
            row["seed"],
            predictions / f"reds_val_{sequence}.mp4",
            config["sampling"],
        )


def clip_score(video, condition_folder):
    stream = cv2.VideoCapture(str(video))
    f1, iou = [], []
    try:
        for frame_index in range(FRAME_COUNT):
            ok, frame = stream.read()
            if not ok or frame.shape[:2] != SIZE[::-1]:
                raise ValueError(
                    f"{video} has a missing or invalid frame at index {frame_index}"
                )
            condition = (
                cv2.imread(
                    str(condition_folder / f"{frame_index:03d}.png"),
                    cv2.IMREAD_GRAYSCALE,
                )
                > 0
            )
            prediction = (
                cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), *THRESHOLDS) > 0
            )
            tp = int((prediction & condition).sum())
            fp = int((prediction & ~condition).sum())
            fn = int((~prediction & condition).sum())
            f1.append(2 * tp / max(1, 2 * tp + fp + fn))
            iou.append(tp / max(1, tp + fp + fn))
        if stream.read()[0]:
            raise ValueError(f"{video} contains more than {FRAME_COUNT} frames")
    finally:
        stream.release()
    return {
        "frames": FRAME_COUNT,
        "edge_f1": sum(f1) / FRAME_COUNT,
        "edge_iou": sum(iou) / FRAME_COUNT,
    }


def score(rows, predictions, controls, output):
    per_clip = []
    for row in rows:
        seq = row["sequence"]
        metrics = clip_score(predictions / f"reds_val_{seq}.mp4", controls / seq)
        per_clip.append({"sequence_id": seq, **metrics})

    with (output / "edge_fidelity_per_clip.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_clip[0]))
        writer.writeheader()
        writer.writerows(per_clip)

    return {
        "n_clips": len(per_clip),
        "n_frames": len(per_clip) * FRAME_COUNT,
        "macro_edge_f1": sum(row["edge_f1"] for row in per_clip) / len(per_clip),
        "macro_edge_iou": sum(row["edge_iou"] for row in per_clip) / len(per_clip),
        "per_clip": per_clip,
        "thresholds": THRESHOLDS,
    }


def main(load=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Score previously generated videos"
    )
    args = parser.parse_args()

    output = args.output_dir
    rows = json.loads(FIXTURES.read_text())
    controls = output / "controls"
    prepare(rows, controls)
    predictions = args.predictions
    if predictions is None:
        predictions = output / "videos"
        render(rows, controls, predictions, load)
    result = json.dumps(score(rows, predictions, controls, output), indent=2)
    (output / "edge_fidelity_summary.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
