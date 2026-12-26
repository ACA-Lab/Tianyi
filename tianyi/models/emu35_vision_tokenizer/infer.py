"""Reconstruct an image with the Emu3.5 vision tokenizer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from emu35.modeling_emu3p5visionvq import Emu3p5VisionVQModel
from huggingface_hub import snapshot_download
from PIL import Image


def load_model(device="cuda"):
    checkpoint = json.loads(Path(__file__).with_name("config.json").read_text())
    directory = snapshot_download(**checkpoint)
    return (
        Emu3p5VisionVQModel.from_pretrained(directory, torch_dtype=torch.float32)
        .eval()
        .to(device)
    )


def prepare_image(image):
    return image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)


@torch.inference_mode()
def reconstruct(model, image, device="cuda"):
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float().to(device)
    latent, _, (_, _, tokens) = model.encode(pixels / 127.5 - 1)
    decoded = model.decode(latent)[0].clamp(-1, 1).permute(1, 2, 0).cpu().numpy()
    rgb = ((decoded + 1) * 127.5).round().astype(np.uint8)
    return Image.fromarray(rgb), tokens.cpu().numpy()


def main(load_tokenizer=load_model, reconstruct_image=reconstruct, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = load_tokenizer()
    with Image.open(args.image) as image:
        result, tokens = reconstruct_image(model, prepare_image(image))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
    np.save(args.output.with_name(args.output.stem + "_tokens.npy"), tokens)


if __name__ == "__main__":
    main()
