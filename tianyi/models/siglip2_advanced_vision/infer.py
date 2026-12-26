"""Encode images with the Advanced Vision SigLIP2 tower and its paired text encoder."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file
from torch.nn.functional import normalize
from transformers import AutoModel, AutoProcessor


def load(*, device="cuda:0"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = snapshot_download(**config["base"])
    model = AutoModel.from_pretrained(
        base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    vision = load_file(hf_hub_download(**config["vision"]))
    model.vision_model.load_state_dict(
        {name.removeprefix("vision_model."): value for name, value in vision.items()}
    )
    return AutoProcessor.from_pretrained(base), model.eval().to(device)


@torch.inference_mode()
def encode_images(processor, model, paths):
    embeddings = []
    for start in range(0, len(paths), 4):
        images = []
        for path in paths[start : start + 4]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(
            model.device, dtype=torch.bfloat16
        )
        embeddings.append(
            normalize(
                model.get_image_features(pixel_values=pixels).float(), dim=-1
            ).cpu()
        )
    return torch.cat(embeddings)


@torch.inference_mode()
def encode_text(processor, model, captions):
    embeddings = []
    for start in range(0, len(captions), 16):
        inputs = processor(
            text=captions[start : start + 16],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(model.device)
        embeddings.append(
            normalize(model.get_text_features(**inputs).float(), dim=-1).cpu()
        )
    return torch.cat(embeddings)


def main(load_model=load):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--text", nargs="+", required=True)
    args = parser.parse_args()
    processor, model = load_model()
    image = encode_images(processor, model, [args.image])
    texts = encode_text(processor, model, args.text)
    print(
        json.dumps(
            [
                {"text": text, "cosine": value}
                for text, value in zip(
                    args.text, (image @ texts.T)[0].tolist(), strict=True
                )
            ]
        )
    )


if __name__ == "__main__":
    main()
