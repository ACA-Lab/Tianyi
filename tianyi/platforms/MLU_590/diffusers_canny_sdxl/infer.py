"""Generate SDXL images from Canny maps and captions on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.controlnet import configure

CONFIG = Path(__file__).resolve().parents[3] / "models/diffusers_canny_sdxl/config.json"


def load_dpm_pipeline(config):
    configure()
    from tianyi.models.sdxl_controlnet import load_dpm_pipeline as load

    return load(config, device="mlu:0")


def generate_from_map(pipe, request, sampling):
    from tianyi.models.sdxl_controlnet import generate_from_map as generate

    generate(pipe, request, sampling, generator_device="mlu:0")


if __name__ == "__main__":
    run_cli(load_dpm_pipeline, generate_from_map, CONFIG, __doc__)
