"""Run ResAdapter v1 on SDXL with one MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/resadapter_v1_sdxl/config.json"


def load_pipeline(config):
    prepare_runtime()

    import torch

    from tianyi.models.resadapter_v1_sdxl.infer import load_pipeline as load_sdxl

    torch.set_num_threads(4)
    return load_sdxl(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
