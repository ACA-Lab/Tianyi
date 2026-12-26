"""Measure edge agreement on the 100 COCO images used with FLUX.1 Canny."""

import argparse
import csv
import hashlib
import json
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from evaluation.coco_control.edge_f1 import tolerant_f1
from evaluation.coco_images import annotation_archive, coco_sources


def captions():
    with annotation_archive() as archive:
        with archive.open("annotations/captions_val2014.json") as stream:
            annotations = json.load(stream)["annotations"]
    first = {}
    for row in sorted(annotations, key=lambda r: r["id"]):
        first.setdefault(row["image_id"], row)

    def selection_key(image_id):
        return hashlib.sha256(f"M000219-COCO-val2014-v1:{image_id}".encode()).digest()

    hashes = json.loads(Path(__file__).with_name("source_hashes.json").read_text())
    return [
        dict(first[i], source_sha256=hashes[str(i)])
        for i in sorted(first, key=selection_key)[:100]
    ]


def condition(source):
    rgb = np.asarray(
        source.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    )
    return Image.fromarray(cv2.Canny(rgb, 50, 200)).convert("RGB")


def score(control, image):
    reference = np.asarray(control.convert("L")) > 0
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    prediction = cv2.Canny(gray, 50, 200) > 0
    return tolerant_f1(reference, prediction, np.ones((7, 7), dtype=np.uint8))


def main():
    from tianyi.models.flux_control import generate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["flux_1_canny_dev"])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--model-package",
        choices=("tianyi.models", "tianyi.platforms.MLU_590"),
        default="tianyi.models",
    )
    args = parser.parse_args()
    output = args.output_dir
    config = json.loads(
        Path(__file__)
        .resolve()
        .parents[2]
        .joinpath("tianyi/models/flux_1_canny_dev/config.json")
        .read_text()
    )
    infer = import_module(f"{args.model_package}.{args.model}.infer")
    pipe = infer.load_pipeline(config)
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (item, source) in enumerate(coco_sources(output, captions())):
        name = f"{i:03d}.png"
        target, saved = conditions / name, output / "images" / name
        with Image.open(source) as image:
            control = condition(image)
        control.save(target)
        seed = 42 + i
        generate(
            pipe,
            dict(image=target, prompt=item["caption"], seed=seed, output=saved),
            config["sampling"],
        )
        with Image.open(saved) as image:
            values = score(control, image)
        rows.append(
            dict(
                image_id=item["image_id"],
                caption_id=item["id"],
                seed=seed,
                precision=values["precision"],
                recall=values["recall"],
                f1=values["score"],
            )
        )
    with (output / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "count": len(rows),
        "macro_mean_f1": float(np.mean([r["f1"] for r in rows])),
        "mean_precision": float(np.mean([r["precision"] for r in rows])),
        "mean_recall": float(np.mean([r["recall"] for r in rows])),
        "std_f1_population": float(np.std([r["f1"] for r in rows])),
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
