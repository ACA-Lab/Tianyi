"""Sample images from the unconditional Fashion-MNIST DDPM."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.fashion_mnist_ddpm_5000.unet import FashionDDPMUNet


def load_model(checkpoint, device="cuda"):
    path = hf_hub_download(**checkpoint)
    model = FashionDDPMUNet()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device=device, dtype=torch.float16)


@torch.inference_mode()
def sample(model, *, seed, size, steps):
    generator = torch.Generator("cpu").manual_seed(seed)
    device = next(model.parameters()).device
    betas = torch.linspace(0.0001, 0.02, 1000, dtype=torch.float32)
    alpha_bars = (1 - betas).cumprod(0).to(device)
    timesteps = torch.linspace(999, 0, steps).round().long().tolist()

    def noise():
        return torch.randn(
            (1, 1, size, size), generator=generator, dtype=torch.float32
        ).to(device)

    image = noise()
    for step, previous in zip(timesteps, [*timesteps[1:], -1], strict=True):
        current = alpha_bars[step]
        prior = alpha_bars[previous] if previous >= 0 else torch.ones((), device=device)
        alpha = current / prior
        beta = 1 - alpha
        timestep = torch.full((1,), step, device=device, dtype=torch.long)
        epsilon = model(image.half(), timestep).float()
        prediction = (image - (1 - current).sqrt() * epsilon) / current.sqrt()
        mean = (prior.sqrt() * beta / (1 - current)) * prediction
        mean += (alpha.sqrt() * (1 - prior) / (1 - current)) * image
        if previous >= 0:
            variance = beta * (1 - prior) / (1 - current)
            image = mean + variance.clamp_min(0).sqrt() * noise()
        else:
            image = mean

    pixels = image[0, 0].clamp(-1, 1).add(1).mul(127.5).round().byte().cpu().numpy()
    return Image.fromarray(pixels)


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--output", type=Path)
    source.add_argument(
        "--requests", type=Path, help="JSONL with seed and output per row"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"seed": args.seed, "output": args.output}]
    )
    model = load_model(config["checkpoint"], device)
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        sample(model, seed=request["seed"], **config["sampling"]).save(output)


if __name__ == "__main__":
    main()
