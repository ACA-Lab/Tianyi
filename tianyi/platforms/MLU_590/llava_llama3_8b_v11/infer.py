"""Describe images with LLaVA Llama 3 8B v1.1 on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.captioning import run_cli
from tianyi.models.llava_llama3_8b_v11.infer import load as load_llava
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).parents[3] / "models" / "llava_llama3_8b_v11" / "config.json"


def load(config):
    set_precision()
    return load_llava(config, device="mlu:0", load_device="cpu")


if __name__ == "__main__":
    run_cli(load, CONFIG, __doc__, seed_device=torch.mlu.manual_seed_all)
