"""COCO pose-conditioned images and CLIP caption retrieval across the 25 prompts."""

import json
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

from evaluation.coco_control._benchmark import (
    HERE,
    OUTPUT,
    coco_sources,
    write_requests,
)

MODEL = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
LIMBS = [
    (15, 13),
    (13, 11),
    (16, 14),
    (14, 12),
    (11, 12),
    (5, 11),
    (6, 12),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (1, 2),
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
]


def draw_pose(size, people):
    canvas = Image.new("RGB", size)
    draw = ImageDraw.Draw(canvas)
    radius = min(size) // 100
    for keypoints in people:
        joints = list(zip(keypoints[::3], keypoints[1::3], keypoints[2::3]))
        for start, end in LIMBS:
            x1, y1, v1 = joints[start]
            x2, y2, v2 = joints[end]
            if v1 > 0 and v2 > 0:
                draw.line((x1, y1, x2, y2), fill=(0, 255, 0), width=2)
        for x, y, visible in joints:
            if visible > 0:
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=(255, 80, 80)
                )
    return canvas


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
def score(output):
    requests = [
        json.loads(line)
        for line in (output / "requests.jsonl").read_text().splitlines()
    ]
    processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION)
    model = (
        CLIPModel.from_pretrained(
            MODEL, revision=REVISION, torch_dtype=torch.float16, use_safetensors=True
        )
        .to("cuda:0")
        .eval()
    )
    captions = [row["prompt"] for row in requests]
    inputs = processor(
        text=captions, padding=True, truncation=True, return_tensors="pt"
    ).to("cuda:0")
    text = model.get_text_features(**inputs).float()
    text /= text.norm(dim=-1, keepdim=True)
    features = []
    for start in range(0, len(requests), 5):
        images = []
        for item in requests[start : start + 5]:
            with Image.open(item["output"]) as image:
                images.append(image.convert("RGB"))
        inputs = processor(images=images, return_tensors="pt").to("cuda:0")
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


if __name__ == "__main__":
    mode, _model = sys.argv[1:]
    if mode == "prepare":
        fixtures = json.loads((HERE / "samples.json").read_text())
        write_requests(OUTPUT, CocoPose(), coco_sources(OUTPUT, fixtures))
    else:
        score(OUTPUT)
