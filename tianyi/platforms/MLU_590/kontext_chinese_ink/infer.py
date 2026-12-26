"""Apply the Chinese Ink adapter to FLUX.1 Kontext on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, edit, load_base

CONFIG = Path(__file__).resolve().parents[3] / "models/kontext_chinese_ink/config.json"


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_base()
    pipe.enable_model_cpu_offload(device="mlu:0")
    apply_lora(pipe, config["lora"])
    return pipe, config["prompt_prefix"]


if __name__ == "__main__":
    run_cli(load_pipeline, partial(edit, generator_device="mlu:0"), CONFIG, __doc__)
