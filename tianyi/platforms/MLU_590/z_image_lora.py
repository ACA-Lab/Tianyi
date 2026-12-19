"""Load a BF16 Z-Image LoRA for model CPU offload on MLU590."""

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.z_image_lora import load_rank_scaled_lora
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.z_image_rope import install as install_rotary


def load_pipeline(
    config, *, adapter_name, low_cpu_mem_usage=False, rotary=install_rotary, threads=8
):
    torch.set_num_threads(threads)
    set_precision()
    rotary()
    source = snapshot_download(**config["base"])
    pipe = ZImagePipeline.from_pretrained(
        source,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=low_cpu_mem_usage,
        local_files_only=True,
    )
    load_rank_scaled_lora(pipe, hf_hub_download(**config["adapter"]), adapter_name)
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe
