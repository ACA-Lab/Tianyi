"""Edit a masked region with MagicQuill's native SD 1.5 pipeline."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw


def read_requests():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return [json.loads(line) for line in args.requests.read_text().splitlines()]
    if args.prompt is None or args.output is None:
        parser.error("--image requires --prompt and --output")
    return [vars(args)]


def read_inputs(request):
    size = (512, 512)
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    if path := request.get("mask"):
        with Image.open(path) as source:
            mask = source.convert("L").resize(size, Image.Resampling.NEAREST)
    else:
        mask = Image.new("L", size)
        ImageDraw.Draw(mask).ellipse((165, 90, 355, 310), fill=255)
    return (
        torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0)[None],
        torch.from_numpy(np.asarray(mask).astype(np.float32) / 255.0)[None],
    )


def generate(model, config, request):
    image, mask = read_inputs(request)
    strokes = torch.zeros_like(mask)
    with torch.no_grad():
        _, edited, _, _ = model.process(
            ckpt_name=config["checkpoint"],
            image=image,
            colored_image=image,
            positive_prompt=request["prompt"],
            mask=mask,
            add_mask=strokes,
            remove_mask=strokes,
            seed=request["seed"],
            **config["sampling"],
        )
    pixels = edited.squeeze(0).detach().float().cpu().clamp(0, 1).numpy()
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((pixels * 255).astype(np.uint8)).save(output)


def load_model(config):
    from MagicQuill import scribble_color_edit

    weights = snapshot_download(**config["weights"])
    root = Path(scribble_color_edit.__file__).resolve().parents[1]
    (root / "models").symlink_to(weights, target_is_directory=True)
    return scribble_color_edit.ScribbleColorEditModel()


def main():
    requests = read_requests()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = load_model(config)
    for request in requests:
        generate(model, config, request)


if __name__ == "__main__":
    main()
