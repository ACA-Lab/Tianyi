"""Generate grayscale Terra-4M heightmaps on Ascend 910B."""

import jax
import jax.numpy as jnp
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from tianyi.models.terra_4m import infer
from tianyi.models.terra_4m.architecture import SinusoidalEmbedding
from tianyi.models.terra_4m.torch_denoiser import Denoiser
from tianyi.platforms.Ascend_910B.device import use_fp32


def pool(x, size):
    return F.max_pool2d(x.float(), size).bfloat16()


def schedule(config, steps, device):
    rates = np.array(list(infer.sampling_rates(config, steps)))
    layer = SinusoidalEmbedding(
        embedding_dim=config["embedding_dim"],
        embedding_max_frequency=config["embedding_max_frequency"],
        dtype=jnp.bfloat16,
    )

    @jax.jit
    def embed(time):
        # Flax resizes the channel axis of the time embedding to one.
        return jax.image.resize(layer.apply({}, time), time.shape, method="nearest")

    embeddings = np.array(jax.vmap(embed)(rates[:, 0]), dtype=np.float32)
    return torch.from_numpy(rates).to(device), torch.from_numpy(embeddings).to(device)


def sample(model, config, seed, rates, embeddings):
    noise = np.array(infer.initial_noise(config, seed))
    noisy = torch.from_numpy(noise).to(rates.device).permute(0, 3, 1, 2)
    for (_, noise, signal, next_noise, next_signal), embedding in zip(
        rates, embeddings, strict=True
    ):
        image = noisy.permute(0, 2, 3, 1)
        x = torch.cat((image, embedding.expand_as(image)), dim=-1)
        residual = model.denoise(x.permute(0, 3, 1, 2))
        image = (noisy - noise * residual) / signal
        noisy = next_signal * image + next_noise * residual

    pixels = ((image[0, 0] + 1) * 127.5).clamp(0, 255)
    return Image.fromarray(pixels.cpu().numpy().astype(np.uint8))


@torch.inference_mode()
def main():
    args = infer.read_args(__doc__)
    jax.config.update("jax_platforms", "cpu")
    use_fp32()
    params, config = infer.load_parameters()
    model = Denoiser(params, config, "npu:0", pool=pool)
    rates, embeddings = schedule(config, args.steps, "npu:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        seed = args.seed + position
        image = sample(model, config, seed, rates, embeddings)
        image.save(args.output_dir / f"generated_{position:03d}_seed{seed}.png")


if __name__ == "__main__":
    main()
