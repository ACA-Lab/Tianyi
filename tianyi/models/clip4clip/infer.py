"""Embed videos and rank them against text with Searchium's CLIP4Clip."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors import safe_open
from torchvision.transforms import (
    CenterCrop,
    Compose,
    InterpolationMode,
    Normalize,
    Resize,
    ToTensor,
)
from transformers import CLIPModel, CLIPTokenizer

REPO = "Searchium-ai/clip4clip-webvid150k"
REVISION = "d2f89850fec28ac1e5cd27db2f0b76d7491e61ce"
PREPROCESS = Compose(
    [
        Resize(224, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        ToTensor(),
        Normalize(
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711),
        ),
    ]
)


def load_model(*, device="cuda"):
    source = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            allow_patterns=[
                "config.json",
                "merges.txt",
                "model.safetensors",
                "special_tokens_map.json",
                "tokenizer_config.json",
                "vocab.json",
            ],
        )
    )
    model = CLIPModel.from_pretrained(source, use_safetensors=True).eval()
    # Transformers leaves these checkpoint entries out of its persistent state.
    with safe_open(source / "model.safetensors", framework="pt") as checkpoint:
        for key in (
            "text_model.embeddings.position_ids",
            "vision_model.embeddings.position_ids",
        ):
            model.get_buffer(key).copy_(checkpoint.get_tensor(key))
    return model.to(device), CLIPTokenizer.from_pretrained(source)


def read_frames(video):
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    frames = []
    try:
        fps = int(capture.get(cv2.CAP_PROP_FPS))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps < 1:
            raise ValueError(f"Cannot read frame rate from {video}")
        # Match the author notebook's one-second steps using integer FPS.
        for index in range(0, count, fps):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(PREPROCESS(Image.fromarray(rgb)))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No frames decoded from {video}")
    return torch.stack(frames)


def normalize(features):
    return features / features.norm(dim=-1, keepdim=True)


@torch.inference_mode()
def similarities(model, tokenizer, videos, captions):
    tokens = tokenizer(captions, padding=True, truncation=True, return_tensors="pt")
    text = normalize(model.get_text_features(**tokens.to(model.device)))
    embeddings = []
    for video in videos:
        frames = read_frames(video).to(model.device)
        visual = normalize(model.get_image_features(pixel_values=frames))
        embeddings.append(normalize(visual.mean(dim=0)))
    return (text @ torch.stack(embeddings).T).cpu().numpy()


def main(load=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, nargs="+", required=True)
    parser.add_argument("--caption", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model, tokenizer = load()
    result = similarities(model, tokenizer, args.video, args.caption)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, result)


if __name__ == "__main__":
    main()
