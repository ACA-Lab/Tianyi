"""Generate images with the XLabs anime LoRA and the native FLUX sampler on C500."""

from pathlib import Path
from unittest.mock import patch

from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import run_cli
from tianyi.models.xlabs_controlnet.model import load_base
from tianyi.platforms.MUXI_C500.xlabs_flux_controlnet_canny.infer import (
    timestep_embedding,
)
from tianyi.platforms.MUXI_C500.xlabs_flux_ip_adapter.infer import draw_noise


def load_pipeline(config):
    pipe = load_base()
    pipe.set_lora(
        local_path=hf_hub_download(**config["lora"]),
        lora_weight=config["lora_weight"],
    )
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    from src.flux import model, xflux_pipeline

    with (
        patch.object(xflux_pipeline, "get_noise", draw_noise),
        patch.object(model, "timestep_embedding", timestep_embedding),
    ):
        return pipe(f"{prompt}, anime", seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
