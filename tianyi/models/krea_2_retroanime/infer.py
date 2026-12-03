"""Generate an image with Krea's Retroanime adapter."""

from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.krea2_native import load_base
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    pipe = load_base(config)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.transformer.load_lora_adapter(
        str(adapter.parent), weight_name=adapter.name, adapter_name="retroanime"
    )
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
