"""Compute raw image-text similarities with Hugging Face vision-language encoders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, set_seed


def checkpoint(config):
    return snapshot_download(**json.loads(config.read_text()))


@torch.inference_mode()
def logits(model, processor, paths, texts, batch_size, text_options, batch_seed=None):
    scores = []
    for start in range(0, len(paths), batch_size):
        if batch_seed is not None:
            set_seed(batch_seed + start)
        images = []
        for path in paths[start : start + batch_size]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        inputs = processor(
            images=images, text=texts, return_tensors="pt", **text_options
        ).to("cuda")
        scores.append(model(**inputs).logits_per_image.float().cpu().numpy())
    return np.concatenate(scores)


def clip_logits(config, dtype, paths, texts):
    directory = checkpoint(config)
    processor = CLIPProcessor.from_pretrained(directory)
    model = (
        CLIPModel.from_pretrained(directory, use_safetensors=True, torch_dtype=dtype)
        .eval()
        .cuda()
    )
    return logits(
        model, processor, paths, texts, 16, {"padding": True, "truncation": True}
    )


def run_cli(similarity, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--text", nargs="+", required=True)
    args = parser.parse_args()
    scores = similarity([args.image], args.text)[0]
    print(
        json.dumps(
            [
                {"text": text, "logit": float(value)}
                for text, value in zip(args.text, scores, strict=True)
            ]
        )
    )
