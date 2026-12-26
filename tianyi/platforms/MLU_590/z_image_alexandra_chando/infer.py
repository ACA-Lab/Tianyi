"""Generate images with the Z-Image Alexandra Chando LoRA on MLU590."""

import warnings
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_alexandra_chando.infer import load_pipeline
from tianyi.platforms.MLU_590.z_image_rope import install


def main():
    import peft.tuners.lora.model as lora

    torch.set_num_threads(8)
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    warnings.filterwarnings("error", message=r"(?i).*(fallback|fall back).*cpu.*")
    install()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/z_image_alexandra_chando/config.json"
    )
    run_cli(partial(load_pipeline, offload_device="mlu"), config, __doc__)


if __name__ == "__main__":
    main()
