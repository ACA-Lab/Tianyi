"""Measure CLIP image-text cosine for the WorldGen preview."""

import json
import math
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from tianyi.platforms.MLU_590.precision import set_precision

CLIP = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


@torch.inference_mode()
def main():
    set_precision()
    torch.set_num_threads(4)
    output = Path("/outputs")
    row = json.loads((output / "requests.jsonl").read_text())
    model = CLIPModel.from_pretrained(CLIP, revision=REVISION).eval().to("mlu:0")
    processor = CLIPProcessor.from_pretrained(CLIP, revision=REVISION)
    with Image.open(row["output"]) as image:
        inputs = processor(
            text=[row["prompt"]],
            images=image.convert("RGB"),
            return_tensors="pt",
            padding=True,
        ).to("mlu:0")
    result = model(**inputs)
    score = torch.nn.functional.cosine_similarity(
        result.image_embeds, result.text_embeds
    ).item()
    if not math.isfinite(score):
        raise ValueError("WorldGen CLIP cosine is non-finite")
    metrics = {"mean_clip_cosine": score, "samples": [{**row, "clip_cosine": score}]}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"CLIP cosine {score:.6f}")


if __name__ == "__main__":
    main()
