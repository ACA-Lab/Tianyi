"""Generate images with Qwen-Image and the Anime IRL LoRA on one MetaX C500."""

from pathlib import Path

import torch
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.qwen_image_anime_irl_lora import infer as a100
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = QwenImagePipeline.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    weight = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        str(weight.parent),
        weight_name=weight.name,
        adapter_name="anime_irl",
        local_files_only=True,
    )
    pipe.enable_model_cpu_offload(device="cuda")
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(a100.__file__).with_name("config.json"), __doc__)
