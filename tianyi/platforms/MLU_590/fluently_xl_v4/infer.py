"""Run Fluently XL v4 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl


def load_pipeline(config):
    from diffusers import EulerAncestralDiscreteScheduler

    files = [
        name.removesuffix(".safetensors") + ".fp16.safetensors"
        if name.endswith(".safetensors")
        else name
        for name in config["component_files"]
    ]
    options = {**config["load_options"], "variant": "fp16"}
    config = {**config, "component_files": files, "load_options": options}
    return load_sdxl(
        config, scheduler=EulerAncestralDiscreteScheduler, upcast_vae=False
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "fluently_xl_v4" / "config.json", __doc__)
