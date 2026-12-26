"""Generate illustrated characters with the FLUX.1-dev LoRA on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from torch.nn import functional as F

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import initial_noise
from tianyi.platforms.MLU_590.flux_dev_lora import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/ghibli_characters_flux_lora/config.json"
)


def generate(pipe, prompt, **sampling):
    from diffusers.pipelines.flux import pipeline_flux

    from tianyi.platforms.MLU_590.flux_joint_attention import joint_attention

    draw = partial(initial_noise, positive_zero=True)
    with (
        patch.object(pipeline_flux, "randn_tensor", draw),
        patch.object(F, "scaled_dot_product_attention", joint_attention),
    ):
        return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )
