"""Generate anime faces with LittleNyima's reverse DDPM sampler."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import UNet2DModel
from PIL import Image


class DDPMSampler:
    """Reverse update adapted from LittleNyima's MIT-licensed sampling_ddpm.py."""

    def __init__(self, num_train_timesteps, beta_start, beta_end, device):
        self.steps = num_train_timesteps
        betas = torch.linspace(beta_start, beta_end, self.steps, dtype=torch.float32)
        alphas = 1.0 - betas
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alpha_products = alphas.cumprod(0).to(device)
        self.timesteps = torch.arange(self.steps - 1, -1, -1, device=device)

    def reverse(self, step, timestep, predicted_noise, image, noise):
        alpha = self.alphas[step]
        alpha_product = self.alpha_products[step]
        mean = (
            image - (1.0 - alpha) / (1 - alpha_product) ** 0.5 * predicted_noise
        ) / alpha**0.5
        if step > 0:
            inverse_variance = alpha / self.betas[step] + 1.0 / (
                1.0 - self.alpha_products[step - 1]
            )
            noise_scale = (1.0 / inverse_variance) ** 0.5
        else:
            noise_scale = torch.zeros_like(timestep)
        return mean + noise_scale * noise

    @torch.inference_mode()
    def sample(self, model):
        size = model.config.sample_size
        image = torch.randn(
            (1, model.config.in_channels, size, size), device=model.device
        )
        for step, timestep in zip(range(self.steps - 1, -1, -1), self.timesteps):
            predicted_noise = model(image, timestep).sample
            image = self.reverse(
                step, timestep, predicted_noise, image, torch.randn_like(image)
            )
        pixels = (image / 2.0 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()[0]
        return Image.fromarray((pixels * 255).round().astype("uint8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = config["model"]
    model = (
        UNet2DModel.from_pretrained(
            source["repo_id"],
            revision=source["revision"],
            torch_dtype=torch.float32,
            use_safetensors=True,
        )
        .to("cuda")
        .eval()
    )
    sampler = DDPMSampler(**config["sampling"], device=model.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        torch.manual_seed(args.seed + position)
        sampler.sample(model).save(args.output_dir / f"{position:04d}.png")


if __name__ == "__main__":
    main()
