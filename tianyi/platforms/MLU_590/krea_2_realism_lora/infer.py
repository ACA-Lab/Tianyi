"""Generate portrait-format images with Krea 2 Realism LoRA on MLU590."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo_pipeline import load_turbo

CONFIG = Path(__file__).resolve().parents[3] / "models/krea_2_realism_lora/config.json"


def load_pipeline(config):
    torch.set_num_threads(8)
    pipe = load_turbo(config)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="realism"
    )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
