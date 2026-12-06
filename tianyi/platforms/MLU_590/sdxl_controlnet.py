"""Load and sample the shared SDXL ControlNet pipeline on MLU590."""

from tianyi.platforms.MLU_590.controlnet import configure


def load_dpm_pipeline(config):
    configure()
    from tianyi.models.sdxl_controlnet import load_dpm_pipeline as load

    return load(config, device="mlu:0")


def generate_from_map(pipe, request, sampling):
    from tianyi.models.sdxl_controlnet import generate_from_map as generate

    generate(pipe, request, sampling, generator_device="mlu:0")
