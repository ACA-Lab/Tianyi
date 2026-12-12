"""Transfer lighting from the second reference onto the first on MLU590."""

import sys
from pathlib import Path

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_adapters(adapters):
    sys.modules["transformer_engine"] = None
    import torch
    from diffusers import QwenImageEditPlusPipeline
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load

    from tianyi.models.qwen_edit_lora import EDIT_2511
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        **EDIT_2511, torch_dtype=torch.bfloat16
    )
    for name, source in adapters.items():
        # Decode the two LoRA files without mmap, then use Diffusers conversion.
        path = Path(hf_hub_download(**source))
        pipe.load_lora_weights(load(path.read_bytes()), adapter_name=name)
    pipe.set_adapters(list(adapters), adapter_weights=[1.0] * len(adapters))
    return pipe


def load_pipeline(config):
    pipe = load_adapters(config["loras"])
    from diffusers import FlowMatchEulerDiscreteScheduler

    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


def edit(pipe, request, sampling):
    import torch
    from PIL import Image

    from tianyi.models.qwen_edit_lora import edit_rgb_pair

    with Image.open(request["image"][0]) as preview:
        width, height = preview.size
    options = dict(sampling)
    scale = options.pop("minimum_side") / min(width, height)
    options.update(width=round(width * scale), height=round(height * scale))

    torch.manual_seed(request["seed"])
    torch.mlu.manual_seed_all(request["seed"])
    edit_rgb_pair(pipe, request, options)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__, image_count=2)
