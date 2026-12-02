"""Load an SDXL checkpoint and its named PEFT adapter."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download


def load_pipeline(config, device="cuda:0", **components):
    torch.set_num_threads(4)
    base = snapshot_download(**config["base"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        variant=config.get("variant"),
        **components,
    )
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="index_lora"
    )
    pipe.set_adapters(["index_lora"], adapter_weights=[config["adapter_scale"]])
    return pipe.to(device)
