"""Generate images with Würstchen Prior and its decoder on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/wuerstchen_prior/config.json"


def load_pipeline(config):
    prepare_runtime()
    import torch

    from tianyi.models.wuerstchen_pipeline import load_pipeline as load_wuerstchen

    torch.set_num_threads(8)
    return load_wuerstchen(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
