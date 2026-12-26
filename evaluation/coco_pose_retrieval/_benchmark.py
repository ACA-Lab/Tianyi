"""COCO pose-conditioned images and CLIP caption retrieval across the 25 prompts."""

import json
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from evaluation.coco_control._benchmark import (
    HERE,
    OUTPUT,
    coco_sources,
    write_requests,
)
from evaluation.coco_pose import draw_pose

MODEL = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


class CocoPose:
    def __init__(self):
        self.people = json.loads(Path(__file__).with_name("keypoints.json").read_text())

    def prepare(self, source, seed, target):
        draw_pose(source.size, self.people[str(seed - 42)]).save(target)


def retrieval(matrix):
    predictions = matrix.argmax(dim=1).cpu().tolist()
    values = matrix.cpu().tolist()
    return [
        {
            "predicted_caption_index": predicted,
            "correct_retrieval": index == predicted,
            "matched_cosine": values[index][index],
        }
        for index, predicted in enumerate(predictions)
    ]


@torch.inference_mode()
def score(output, device="cuda:0"):
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION)
    model = (
        CLIPModel.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.float16, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    captions = [row["prompt"] for row in requests]
    inputs = processor(
        text=captions, padding=True, truncation=True, return_tensors="pt"
    ).to(device)
    text = model.get_text_features(**inputs).float()
    text /= text.norm(dim=-1, keepdim=True)
    features = []
    for start in range(0, len(requests), 5):
        images = []
        for item in requests[start : start + 5]:
            with Image.open(item["output"]) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to(device)
        inputs["pixel_values"] = inputs["pixel_values"].half()
        vectors = model.get_image_features(**inputs).float()
        features.append(vectors / vectors.norm(dim=-1, keepdim=True))
    matrix = torch.cat(features) @ text.T
    samples = [
        {"image_id": row["image_id"], "seed": row["seed"], **stats}
        for row, stats in zip(requests, retrieval(matrix))
    ]
    value = sum(row["correct_retrieval"] for row in samples) / len(samples)
    (output / "result.json").write_text(
        json.dumps(
            {
                "sample_count": len(samples),
                "mean": value,
                "similarity_matrix": matrix.cpu().tolist(),
                "samples": samples,
            },
            indent=2,
        )
        + "\n"
    )
    print(value)


def main(device="cuda:0"):
    mode, _model = sys.argv[1:]
    if mode == "prepare":
        fixtures = json.loads((HERE / "samples.json").read_text())
        write_requests(OUTPUT, CocoPose(), coco_sources(OUTPUT, fixtures))
    else:
        score(OUTPUT, device)


if __name__ == "__main__":
    main()
