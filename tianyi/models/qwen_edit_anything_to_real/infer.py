"""Edit an RGB image with Qwen Edit Anything2Real Alpha."""

from functools import partial
from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2509, edit_rgb

edit = partial(edit_rgb, size=(512, 512))


def load_adapter(pipe, config):
    weights = load_file(hf_hub_download(**config["lora"]), device="cpu")
    state = {
        key.replace(".lora.down.weight", ".lora_A.weight").replace(
            ".lora.up.weight", ".lora_B.weight"
        ): tensor
        for key, tensor in weights.items()
    }
    name = config["adapter_name"]
    pipe.load_lora_weights(state, adapter_name=name, low_cpu_mem_usage=False)
    pipe.set_adapters([name], adapter_weights=[config["adapter_weight"]])


def load_pipeline(config):
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        **EDIT_2509, torch_dtype=torch.bfloat16
    )
    load_adapter(pipe, config)
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
