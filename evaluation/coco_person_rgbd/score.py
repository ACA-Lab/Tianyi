"""Generate the 100 COCO RGB/depth pairs and measure RGB caption alignment."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from evaluation.coco_person_rgbd.data import captions

CLIP = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


@torch.inference_mode()
def score_images(cases, output, device="cuda"):
    model = CLIPModel.from_pretrained(CLIP, revision=REVISION).eval().to(device)
    processor = CLIPProcessor.from_pretrained(CLIP, revision=REVISION)
    scores = []
    with (output / "samples.jsonl").open("w") as stream:
        for index, row in enumerate(cases):
            with Image.open(output / f"{index:03d}_rgb.png") as image:
                batch = processor(
                    text=[row["caption"]],
                    images=image.convert("RGB"),
                    return_tensors="pt",
                    padding=True,
                )
            result = model(**batch.to(device))
            value = torch.nn.functional.cosine_similarity(
                result.image_embeds, result.text_embeds
            ).item()
            scores.append(value)
            record = {
                "image_id": row["image_id"],
                "caption_id": row["id"],
                "seed": 42 + index,
                "clip_cosine": value,
            }
            stream.write(json.dumps(record) + "\n")
    return {"samples": len(scores), "mean_rgb_clip_cosine": sum(scores) / len(scores)}


def evaluate(infer, output_dir, score_device):
    output_dir.mkdir(parents=True, exist_ok=True)
    cases = captions()
    pipe = infer.load_model()
    for index, row in enumerate(cases):
        rgb, depth = infer.generate(pipe, row["caption"], 42 + index)
        rgb.save(output_dir / f"{index:03d}_rgb.png")
        depth.save(output_dir / f"{index:03d}_depth.png")
    del pipe
    summary = score_images(cases, output_dir, score_device)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--score-device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    infer = import_module(f"tianyi.models.{args.model}.infer")
    evaluate(infer, args.output_dir, args.score_device)


if __name__ == "__main__":
    main()
