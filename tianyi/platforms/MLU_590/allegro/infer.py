"""Generate an 88-frame Allegro clip on MLU590."""

from math import prod
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils._pytree import tree_map

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def rotary_embeddings(*, device, **kwargs):
    from diffusers.models.embeddings import get_3d_rotary_pos_embed_allegro

    values = get_3d_rotary_pos_embed_allegro(device=torch.device("cpu"), **kwargs)
    return tree_map(lambda value: value.to(device), values)


class AllegroNoise:
    """The initial latent and 100 Euler draws share one Philox stream per clip."""

    def __init__(self):
        self.generator = None
        self.counter = 0

    def __call__(self, shape, *, generator, device, dtype, **kwargs):
        if generator is not self.generator:
            self.generator = generator
            self.counter = 0
        count = prod(shape)
        noise = normal_noise(
            generator.initial_seed(), self.counter, count, round_words=True
        )
        # A100 draws four values per Philox counter on each of 108 SMs.
        block = 4 * min((count + 255) // 256 * 256, 108 * 2048)
        self.counter += (count + block - 1) // block
        return torch.from_numpy(noise).view(shape).to(dtype).to(device)


def main():
    prepare_runtime()
    torch.set_num_threads(6)
    from diffusers.pipelines.allegro import pipeline_allegro
    from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler

    from tianyi.models.allegro_video import load_pipeline

    config = Path(__file__).resolve().parents[3] / "models/allegro/config.json"
    noise = AllegroNoise()
    with (
        patch.object(pipeline_allegro, "randn_tensor", noise),
        patch.object(euler, "randn_tensor", noise),
        patch.object(
            pipeline_allegro, "get_3d_rotary_pos_embed_allegro", rotary_embeddings
        ),
    ):
        run_cli(
            load_pipeline,
            config,
            generator_device="mlu:0",
            offload_device="mlu:0",
            inference_context=torch.no_grad,
        )


if __name__ == "__main__":
    main()
