"""Score first, middle and last frames with CLIP ViT-L/14."""

import csv
import json
from pathlib import Path
from statistics import mean

import cv2
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

CLIP = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"


def sample_frames(video):
    capture = cv2.VideoCapture(str(video))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count != 49:
            raise ValueError(f"Expected 49 frames in {video}, got {count}")
        indices = (0, count // 2, count - 1)
        images = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index} in {video}")
            images.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    return indices, images


@torch.no_grad()
def main(device="cuda"):
    output = Path("/outputs")
    with (output / "dataset/metadata.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 15:
        raise ValueError(f"Expected 15 camera requests, got {len(rows)}")

    processor = CLIPProcessor.from_pretrained(CLIP, revision=REVISION)
    model = CLIPModel.from_pretrained(CLIP, revision=REVISION).eval().to(device)
    samples = []
    for row in rows:
        video = output / "videos" / row["name"] / f"video_seed={row['seed']}.mp4"
        indices, images = sample_frames(video)
        inputs = processor(
            text=[row["prompt"]],
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(device)
        logits = model(**inputs).logits_per_image[:, 0]
        scores = (logits / model.logit_scale.exp()).float().cpu().tolist()
        samples.append(
            {
                "name": row["name"],
                "seed": int(row["seed"]),
                "frame_indices": indices,
                "cosine_scores": scores,
                "mean": mean(scores),
            }
        )

    metrics = {
        "metric": "clip_vit_l14_frame_text_cosine",
        "sample_count": len(samples),
        "mean": mean(row["mean"] for row in samples),
        "samples": samples,
    }
    (output / "clip_frame_text.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
