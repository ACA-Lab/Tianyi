"""Generate video with Wan2.2 UnifiedReward Flex."""

from pathlib import Path

import torch
from diffusers import UniPCMultistepScheduler, WanPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = WanPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=4.0
    )
    tensors = load_file(hf_hub_download(**config["adapter"]))
    high = {k: v for k, v in tensors.items() if k.startswith("transformer.")}
    low = {
        k.replace("transformer_2.", "transformer.", 1): v
        for k, v in tensors.items()
        if k.startswith("transformer_2.")
    }
    pipe.load_lora_weights(high, adapter_name="high")
    pipe.load_lora_weights(low, adapter_name="low", load_into_transformer_2=True)
    pipe.transformer.set_adapters("high", 2.0)
    pipe.transformer_2.set_adapters("low", 2.0)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
