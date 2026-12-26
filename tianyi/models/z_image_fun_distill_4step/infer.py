"""Apply the Fun Distill four-step adapter to the original Z-Image base."""

from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    torch.set_num_threads(4)
    base = snapshot_download(**config["checkpoint"])
    pipe = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    weights = load_file(hf_hub_download(**config["lora"]))
    adapter = {
        key.replace("lora_unet__", "lora_unet_"): tensor
        for key, tensor in weights.items()
    }
    pipe.load_lora_weights(adapter, adapter_name="fun_distill")
    pipe.set_adapters(["fun_distill"], adapter_weights=[0.8])
    if device is not None:
        return pipe.to(device)
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
