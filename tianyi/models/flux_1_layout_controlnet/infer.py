"""Generate an image conditioned on a semantic layout with FLUX.1."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.flux_controlnet import load_controlnet, load_pipeline


@torch.inference_mode()
def generate(pipe, layout, prompt, seed, sampling):
    with Image.open(layout) as image:
        control = image.convert("RGB").resize((sampling["width"], sampling["height"]))
    return pipe(
        prompt=prompt,
        control_image=control,
        generator=torch.Generator("cpu").manual_seed(seed),
        **sampling,
    ).images[0]


def main(*, offload_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(4)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(
        load_controlnet(config["controlnet"]),
        offload="sequential",
        offload_device=offload_device,
    )
    image = generate(pipe, args.layout, args.prompt, args.seed, config["sampling"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)


if __name__ == "__main__":
    main()
