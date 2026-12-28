"""Generate or edit an image with LongCat-Image on one Ascend 910B."""

from functools import partial
from pathlib import Path

import torch
from diffusers import LongCatImageEditPipeline

from tianyi.models import image_to_image, text_to_image
from tianyi.models.longcat_image_pipeline import edit, load_pipeline
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2 import RotaryEmbedding


class EditPipeline(LongCatImageEditPipeline):
    def prepare_latents(
        self,
        image,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        prompt_embeds_length,
        device,
        generator,
        latents=None,
    ):
        # Diffusers casts integer image coordinates to FP64. Keep that cast on CPU.
        noise, encoded, ids, image_ids = super().prepare_latents(
            image,
            batch_size,
            num_channels_latents,
            height,
            width,
            dtype,
            prompt_embeds_length,
            torch.device("cpu"),
            generator,
            latents,
        )
        return noise.to(device), encoded, ids.to(device), image_ids.float().to(device)


def load(config, **options):
    pipe = load_pipeline(config, **options)
    pipe.transformer.pos_embed = RotaryEmbedding(pipe.transformer.pos_embed)
    return pipe


def main(name, *, editing=False):
    use_fp32()
    torch.set_num_threads(4)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with cpu_generator():
        if editing:
            loader = partial(load, pipeline_class=EditPipeline, offload_device="npu")
            image_to_image.run_cli(loader, edit, config, __doc__)
        else:
            text_to_image.run_cli(partial(load, device="npu:0"), config, __doc__)
