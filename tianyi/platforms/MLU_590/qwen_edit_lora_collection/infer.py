"""Edit images with the Anime adapter from the Qwen Image Edit 2511 collection."""

import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from safetensors.torch import load_file

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    for backend in ("transformer_engine", "xformers", "deepspeed"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora
    from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel

    from tianyi.models.qwen_edit_lora import EDIT_2511

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    torch.set_num_threads(8)
    base = snapshot_download(
        EDIT_2511["pretrained_model_name_or_path"], revision=EDIT_2511["revision"]
    )
    transformer = QwenImageTransformer2DModel.from_pretrained(
        base,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16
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
    pipe.set_adapters(config["active_adapter"], 1.0)
    return pipe.to("mlu:0")


def edit(pipe, request, sampling):
    from tianyi.models.diffusers_img2img import sample_image

    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, [image], generator_device="mlu:0")


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_edit_lora_collection/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
