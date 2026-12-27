"""Prepare SAM region maps and score the generated segmentation boundaries."""

import argparse
import json
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
import torch
from PIL import Image
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

from evaluation.geneval.coco_references import make_reference

FIXTURES = Path(__file__).resolve().parents[1] / "geneval/coco_val2014.jsonl"
SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"
SAM_SHA256 = "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e"
RADIUS = 3
SIZE = 512


def load_sam(device="cuda:0"):
    directory = Path(torch.hub.get_dir()) / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / SAM_URL.rsplit("/", 1)[-1]
    if not checkpoint.is_file():
        torch.hub.download_url_to_file(SAM_URL, str(checkpoint), hash_prefix=SAM_SHA256)
    sam = sam_model_registry["vit_h"](checkpoint=str(checkpoint)).to(device).eval()
    return SamAutomaticMaskGenerator(sam)


def sam_map(generator, image, seed):
    np.random.seed(seed)
    regions = generator.generate(np.asarray(image))
    overlay = Image.new("RGB", image.size)
    for region in sorted(regions, key=lambda mask: mask["area"], reverse=True):
        color = tuple(int(np.random.randint(255, dtype=np.uint8)) for _ in range(3))
        mask = Image.fromarray(region["segmentation"].astype(np.uint8) * 255)
        overlay.paste(color, (0, 0, image.width, image.height), mask)
    return overlay, len(regions)


def resize_condition(image):
    # Preserve the frozen Lanczos pass order when the height shrinks faster.
    if image.height > SIZE and image.height - SIZE > 2 * (image.width - SIZE):
        image = image.resize((image.width, SIZE), Image.Resampling.LANCZOS)
    return image.resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def prepare(output, generator):
    maps = output / "conditions"
    maps.mkdir(exist_ok=True)
    requests = []
    mask_counts = []
    for position, line in enumerate(FIXTURES.read_text().splitlines()):
        fixture = json.loads(line)
        reference = resize_condition(make_reference(fixture["sources"]))
        name = f"{position:03d}.png"
        seed = 42 + position
        overlay, count = sam_map(generator, reference, seed)
        overlay.save(maps / name)
        requests.append(
            {
                "image": f"/outputs/conditions/{name}",
                "prompt": fixture["prompt"],
                "seed": seed,
                "output": f"/outputs/generated/{name}",
            }
        )
        mask_counts.append(count)
    (maps / "mask_counts.json").write_text(json.dumps(mask_counts) + "\n")
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in requests)
    )


def boundaries(image):
    colors = np.asarray(image)
    edges = np.zeros(colors.shape[:2], dtype=bool)
    horizontal = np.any(colors[:, 1:] != colors[:, :-1], axis=-1)
    vertical = np.any(colors[1:] != colors[:-1], axis=-1)
    edges[:, 1:] |= horizontal
    edges[:, :-1] |= horizontal
    edges[1:] |= vertical
    edges[:-1] |= vertical
    return edges


def edge_metrics(condition, generated):
    condition_count = int(condition.sum())
    generated_count = int(generated.sum())
    if not condition_count or not generated_count:
        value = float(condition_count == generated_count)
        return value, value, value
    window = np.ones((2 * RADIUS + 1, 2 * RADIUS + 1), dtype=np.uint8)
    near_condition = cv2.dilate(condition.astype(np.uint8), window)
    near_generated = cv2.dilate(generated.astype(np.uint8), window)
    precision = float(near_condition[generated].mean())
    recall = float(near_generated[condition].mean())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def score(output, generator):
    maps = output / "generated_sam_maps"
    maps.mkdir(exist_ok=True)
    rows = []
    counts = json.loads((output / "conditions/mask_counts.json").read_text())
    for position, line in enumerate(
        (output / "requests.jsonl").read_text().splitlines()
    ):
        request = json.loads(line)
        condition_path = Path(request["image"])
        with Image.open(condition_path) as image:
            condition = boundaries(image.convert("RGB"))
        with Image.open(request["output"]) as image:
            generated, count = sam_map(generator, image.convert("RGB"), request["seed"])
        generated.save(maps / condition_path.name)
        precision, recall, f1 = edge_metrics(condition, boundaries(generated))
        rows.append(
            {
                "position": position,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "condition_mask_count": counts[position],
                "generated_mask_count": count,
            }
        )
    metrics = {
        f"macro_{key}": mean(row[key] for row in rows)
        for key in ("precision", "recall", "f1")
    }
    result = {"tolerance_pixels": RADIUS, **metrics, "samples": rows}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def main(*, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score"))
    args = parser.parse_args()
    run = prepare if args.phase == "prepare" else score
    run(Path("/outputs"), load_sam(device))


if __name__ == "__main__":
    main()
