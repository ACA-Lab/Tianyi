"""Generate images with KREA's aesthetic ControlNet on MLU590."""

from functools import partial
from importlib import import_module
from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.krea_aesthetic_controlnet.noise import draw
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.krea_aesthetic_controlnet.infer import load_pipeline as load_krea

    conditioned = load_krea(config, device="mlu:0")
    pipe = conditioned.func
    for model in (pipe.unet, pipe.controlnet, pipe.vae):
        use_centered_group_norm(model, compensate=True)
    return conditioned


def generate(conditioned, prompt, *, seed, **sampling):
    pipe = conditioned.func
    pipeline = import_module(type(pipe).__module__)
    scheduler = import_module(type(pipe.scheduler).__module__)
    draws = count()

    def sample(randn, *args, **kwargs):
        native = randn(*args, **kwargs)
        values = draw(seed, next(draws), native.numel())
        return torch.from_numpy(values).reshape_as(native).to(native.device)

    with (
        patch.object(pipeline, "randn_tensor", partial(sample, pipeline.randn_tensor)),
        patch.object(
            scheduler, "randn_tensor", partial(sample, scheduler.randn_tensor)
        ),
    ):
        return generate_image(conditioned, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3]
        / "models/krea_aesthetic_controlnet/config.json",
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
