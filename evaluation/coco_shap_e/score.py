"""Score 20 rendered views per COCO input with CLIP R-Precision@1."""

import torch
from PIL import Image
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPProcessor

CLIP = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
VIEW_COUNT = 20


def read_view(path):
    with Image.open(path) as image:
        if image.size != (128, 128):
            raise ValueError(f"Expected a native 128-pixel view: {path}")
        return image.convert("RGB")


@torch.inference_mode()
def score(rows, *, device="cuda"):
    torch.get_device_module(torch.device(device)).empty_cache()
    clip = (
        CLIPModel.from_pretrained(
            CLIP, revision=REVISION, torch_dtype=torch.float16, use_safetensors=True
        )
        .eval()
        .to(device)
    )
    processor = CLIPProcessor.from_pretrained(CLIP, revision=REVISION)
    tokens = processor(
        text=[row["caption"] for row in rows],
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)
    text = normalize(clip.get_text_features(**tokens).float(), dim=-1)
    paths = [
        row["output"] / f"frame_{index:02d}.png"
        for row in rows
        for index in range(VIEW_COUNT)
    ]
    embeddings = []
    for start in range(0, len(paths), 32):
        images = [read_view(path) for path in paths[start : start + 32]]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"]
        features = clip.get_image_features(
            pixel_values=pixels.to(device, torch.float16)
        )
        embeddings.append(normalize(features.float(), dim=-1))
    views = torch.cat(embeddings).reshape(len(rows), VIEW_COUNT, -1)
    pooled = normalize(views.mean(dim=1), dim=-1)
    predictions = (pooled @ text.T).argmax(dim=1).tolist()
    paired = [
        max(0.0, (features @ caption).mean().item()) * 100.0
        for features, caption in zip(views, text)
    ]
    return {
        "metric": "CLIP R-Precision@1",
        "value": sum(predicted == i for i, predicted in enumerate(predictions))
        / len(rows),
        "clip_score": sum(paired) / len(rows),
        "samples": [
            {
                "caption_id": row["caption_id"],
                "predicted_caption_id": rows[predicted]["caption_id"],
                "clip_score": similarity,
            }
            for row, predicted, similarity in zip(rows, predictions, paired)
        ],
    }
