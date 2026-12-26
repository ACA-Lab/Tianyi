"""Apply one or more named LoRAs to the Qwen-Image pipeline."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download


def create_pipeline(config, pipeline_class):
    torch.set_num_threads(4)
    base = snapshot_download(**config["base"])
    pipe = pipeline_class.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    for name, source in config["adapters"].items():
        adapter = Path(hf_hub_download(**source))
        pipe.load_lora_weights(
            str(adapter.parent), weight_name=adapter.name, adapter_name=name
        )
    pipe.set_adapters(list(config["adapters"]), adapter_weights=config["weights"])
    return pipe


def load_pipeline(config):
    pipe = create_pipeline(config, QwenImagePipeline)
    pipe.enable_sequential_cpu_offload()
    return pipe
