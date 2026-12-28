"""Generate 256 × 256 Terra-4M heightmaps on MetaX C500."""

import jax
import numpy as np
import torch
from PIL import Image

from tianyi.models.terra_4m import infer
from tianyi.platforms.MUXI_C500.terra_4m.denoiser import Terra


def sample(model, cfg, seed, rates):
    noisy = torch.from_numpy(np.array(infer.initial_noise(cfg, seed))).to(rates.device)
    for time, noise, signal, next_noise, next_signal in rates:
        residual = model(noisy, time)
        image = (noisy - noise * residual) / signal
        noisy = next_signal * image + next_noise * residual
    pixels = ((image[0, :, :, 0] + 1) * 127.5).clamp(0, 255).to(torch.uint8)
    return Image.fromarray(pixels.cpu().numpy())


@torch.inference_mode()
def main():
    args = infer.read_args(__doc__)
    jax.config.update("jax_platforms", "cpu")
    device = torch.device("cuda:0")
    params, cfg = infer.load_parameters()
    model = Terra(params, cfg, device)
    rates = torch.from_numpy(np.array(list(infer.sampling_rates(cfg, args.steps)))).to(
        device
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        seed = args.seed + position
        image = sample(model, cfg, seed, rates)
        image.save(args.output_dir / f"generated_{position:03d}_seed{seed}.png")


if __name__ == "__main__":
    main()
