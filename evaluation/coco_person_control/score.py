"""Score caption alignment for COCO-conditioned models and edge agreement for Canny."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from evaluation.coco_control.canny import edges
from evaluation.coco_control.edge_f1 import tolerant_f1
from evaluation.coco_images import coco_sources
from evaluation.coco_person_rgbd.data import captions
from evaluation.coco_person_rgbd.score import CLIP, REVISION
from evaluation.coco_pose import draw_pose


def canny_f1(condition, output):
    reference = (
        np.asarray(condition.convert("L").resize(output.size, Image.Resampling.NEAREST))
        > 127
    )
    predicted = edges(output) > 0
    kernel = np.ones((3, 3), np.uint8)
    return tolerant_f1(reference, predicted, kernel)["score"]


@torch.inference_mode()
def measure(cases, directory, *, score_edges, device="cuda"):
    clip = CLIPModel.from_pretrained(CLIP, revision=REVISION).eval().to(device)
    processor = CLIPProcessor.from_pretrained(CLIP, revision=REVISION)
    rows = []
    for start in range(0, len(cases), 8):
        batch = cases[start : start + 8]
        images = []
        for row in batch:
            with Image.open(row["output"]) as image:
                images.append(image.convert("RGB"))
        data = processor(
            text=[row["caption"] for row in batch],
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        result = clip(**data.to(device))
        text = torch.nn.functional.normalize(result.text_embeds.float(), dim=-1)
        image = torch.nn.functional.normalize(result.image_embeds.float(), dim=-1)
        for row, rgb, cosine in zip(
            batch, images, (text * image).sum(-1).tolist(), strict=True
        ):
            record = {
                "image_id": row["image_id"],
                "seed": row["seed"],
                "clip_cosine": cosine,
            }
            if score_edges:
                with Image.open(row["condition"]) as condition:
                    record["canny_f1"] = canny_f1(condition, rgb)
            rows.append(record)
    (directory / "samples.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    values = [row["clip_cosine"] for row in rows]
    summary = {
        "count": len(rows),
        "clip_text_image_cosine_mean": float(np.mean(values)),
        "clip_text_image_cosine_std": float(np.std(values, ddof=1)),
    }
    if score_edges:
        summary["canny_edge_f1_tolerance_1px_mean"] = float(
            np.mean([row["canny_f1"] for row in rows])
        )
    return summary


def canny_map(image):
    return Image.fromarray(edges(image)).convert("RGB")


def prepare_cases(directory, config, kind, *, device="cuda"):
    sources = json.loads(Path(__file__).with_name("image_hashes.json").read_text())
    records = captions(include_keypoints=kind == "openpose")
    for row in records:
        row["source_sha256"] = sources[str(row["image_id"])]
    inputs = directory / "conditions"
    inputs.mkdir(parents=True, exist_ok=True)
    cases = []
    if kind == "midas":
        from evaluation.coco_person_control.midas import Midas

        depth_map = Midas(
            (config["sampling"]["height"], config["sampling"]["width"]), device
        )
    elif kind == "zoe":
        from evaluation.coco_person_control.zoe import ZoeDepth

        depth_map = ZoeDepth(
            (config["sampling"]["width"], config["sampling"]["height"]), device
        )
    for index, (row, source) in enumerate(coco_sources(directory, records)):
        name = f"{index:03d}_{row['image_id']:012d}.png"
        condition = inputs / name
        with Image.open(source) as photo:
            if kind == "openpose":
                width = max(2, min(photo.size) // 180)
                control = draw_pose(photo.size, row["keypoints"], line_width=width)
            elif kind in ("midas", "zoe"):
                control = depth_map(photo.convert("RGB"))
            else:
                control = canny_map(photo.convert("RGB"))
            control.save(condition)
        output = directory / "images" / name
        seed = 42 + index
        cases.append(dict(row, condition=condition, output=output, seed=seed))
    return cases


def main(model_package="tianyi.models", device="cuda", *, condition_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--conditions-dir", type=Path)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = Path(__file__).resolve().parents[2] / "tianyi/models" / args.model
    config = json.loads((model / "config.json").read_text())
    kind = config.get("condition", "canny")
    if args.conditions_dir is None:
        cases = prepare_cases(
            args.output_dir, config, kind, device=condition_device or device
        )
    else:
        if kind != "zoe":
            parser.error("--conditions-dir requires ZoeDepth")
        cases = []
        for index, row in enumerate(captions()):
            name = f"{index:03d}_{row['image_id']:012d}.png"
            condition = (args.conditions_dir / name).resolve(strict=True)
            output = args.output_dir / "images" / name
            cases.append(dict(row, condition=condition, output=output, seed=42 + index))
    pipe = infer.load_dpm_pipeline(config)
    for row in cases:
        request = {
            "image": row["condition"],
            "prompt": row["caption"],
            "seed": row["seed"],
            "output": row["output"],
        }
        infer.generate_from_map(pipe, request, config["sampling"])
    del pipe
    result = measure(cases, args.output_dir, score_edges=kind == "canny", device=device)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
