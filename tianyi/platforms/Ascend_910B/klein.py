"""Generate or edit images with FLUX.2 Klein on Ascend 910B."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from tianyi.models import text_to_image
from tianyi.models.flux2_klein.model import edit, edit_pair, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.flux2 import RotaryEmbedding
from tianyi.platforms.Ascend_910B.noise import draw_noise, klein_latents


def load(config, *, loader):
    pipe = loader(config, device="npu:0")
    pipe.transformer.pos_embed = RotaryEmbedding(pipe.transformer.pos_embed)
    return pipe


def generate_images(name, loader=load_pipeline, *, noise=draw_noise):
    from diffusers.pipelines.flux2 import pipeline_flux2_klein

    def generate(pipe, prompt, *, seed, generator_device, **sampling):
        return text_to_image.generate_image(
            pipe, prompt, seed=seed, generator_device="npu:0", **sampling
        )

    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with patch.object(pipeline_flux2_klein, "randn_tensor", noise):
        text_to_image.run_cli(
            partial(load, loader=loader), config, __doc__, generate=generate
        )


def edit_image(pipe, request, sampling, *, image_list):
    params = {**sampling, "latents": klein_latents(request["seed"])}
    edit(pipe, request, params, image_list=image_list, generator_device="npu:0")


def main(name, loader=load_pipeline, *, image_list=True):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(
        partial(load, loader=loader),
        partial(edit_image, image_list=image_list),
        config,
        __doc__,
    )


def main_pair(name, description, *, size=(512, 512), edit_fn=None):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with cpu_generator():
        run_cli(
            partial(load, loader=load_pipeline),
            edit_fn or partial(edit_pair, size=size),
            config,
            description,
            image_count=2,
        )
