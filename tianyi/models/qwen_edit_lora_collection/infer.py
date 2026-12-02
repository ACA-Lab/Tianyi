"""Run the active Anime adapter from the Qwen Image Edit 2511 LoRA collection."""

from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511


def load_pipeline(config):
    torch.set_num_threads(8)
    transformer = QwenImageTransformer2DModel.from_pretrained(
        **EDIT_2511,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        **EDIT_2511, transformer=transformer, torch_dtype=torch.bfloat16
    )
    for adapter in config["adapters"]:
        path = hf_hub_download(
            config["repo_id"], adapter["weight_name"], revision=config["revision"]
        )
        # The source PEFT weights include the training adapter name in every key.
        weights = {
            "transformer." + key.replace(".default.weight", ".weight"): tensor
            for key, tensor in load_file(path).items()
        }
        pipe.load_lora_weights(
            weights, adapter_name=adapter["name"], low_cpu_mem_usage=False
        )
        pipe.set_adapters(adapter["name"], 1.0)
    device_map = infer_auto_device_map(
        transformer,
        max_memory={0: "18GiB", 1: "24GiB"},
        dtype=torch.bfloat16,
        no_split_module_classes=transformer._no_split_modules,
    )
    pipe.transformer = dispatch_model(transformer, device_map=device_map, main_device=0)
    pipe.text_encoder.to("cuda:0")
    pipe.vae.to("cuda:0")
    pipe.set_adapters(config["active_adapter"], 1.0)
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, [image], generator_device="cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
