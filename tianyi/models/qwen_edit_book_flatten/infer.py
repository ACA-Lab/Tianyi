"""Flatten a book image with the 2509 book and four-step Lightning adapters."""

from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2509


def place_on_a100(pipe):
    transformer = pipe.transformer
    device_map = infer_auto_device_map(
        transformer,
        max_memory={0: "12GiB", 1: "16GiB", 2: "16GiB"},
        dtype=torch.bfloat16,
        no_split_module_classes=transformer._no_split_modules,
    )
    pipe.transformer = dispatch_model(transformer, device_map=device_map, main_device=0)
    pipe.text_encoder.to("cuda:0")
    pipe.vae.to("cuda:0")


def load_pipeline(config, *, place_pipeline=place_on_a100):
    transformer = QwenImageTransformer2DModel.from_pretrained(
        **EDIT_2509,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        **EDIT_2509, transformer=transformer, torch_dtype=torch.bfloat16
    )
    weights = load_file(hf_hub_download(**config["book_lora"]), device="cpu")
    book = {
        key.replace("diffusion_model.", "transformer.", 1): tensor
        for key, tensor in weights.items()
    }
    pipe.load_lora_weights(book, adapter_name="book", low_cpu_mem_usage=False)
    del book, weights

    lightning = load_file(hf_hub_download(**config["lightning_lora"]), device="cpu")
    pipe.load_lora_weights(
        pipe.lora_state_dict(lightning),
        adapter_name="lightning",
        low_cpu_mem_usage=False,
    )
    pipe.set_adapters(["book", "lightning"], adapter_weights=[1.0, 1.0])
    place_pipeline(pipe)
    return pipe


def edit(pipe, request, sampling, *, generator_device="cuda:0"):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    instruction = "flatten and crop the book image, remove the middle crease, zoom in "
    request = {**request, "prompt": instruction + request["prompt"]}
    sample_image(pipe, request, sampling, [image], generator_device=generator_device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
