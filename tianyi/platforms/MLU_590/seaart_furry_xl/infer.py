"""Generate illustrations with SeaArt Furry XL on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/seaart_furry_xl/config.json"


if __name__ == "__main__":
    prepare_runtime()

    import torch

    from tianyi.models.seaart_furry_xl.infer import load_pipeline

    torch.set_num_threads(4)
    run_cli(partial(load_pipeline, device="mlu:0"), CONFIG, __doc__)
