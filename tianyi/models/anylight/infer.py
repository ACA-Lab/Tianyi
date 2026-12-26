"""Transfer lighting from a Blender reference to a Material Preview image."""

from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, QwenImageEditPlusPipeline
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, _load_adapter

CONFIG = Path(__file__).with_name("config.json")


def create_pipeline(config, pipeline_class):
    torch.set_num_threads(4)
    pipe = pipeline_class.from_pretrained(**EDIT_2511, torch_dtype=torch.bfloat16)
    adapters = config["adapters"]
    for name, source in adapters.items():
        _load_adapter(pipe, source, name)
    pipe.set_adapters(list(adapters), adapter_weights=[1.0, 1.0])
    if "scheduler" in config:
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
            config["scheduler"]
        )
    return pipe


def load_pipeline(config):
    pipe = create_pipeline(config, QwenImageEditPlusPipeline)
    pipe.enable_sequential_cpu_offload()
    return pipe


def edit(pipe, request, sampling):
    preview, reference = request["image"]
    with Image.open(preview) as source, Image.open(reference) as light:
        images = [source.convert("RGB"), light.convert("RGB")]
    width, height = images[0].size
    options = dict(sampling)
    scale = options.pop("minimum_side") / min(width, height)
    options.update(width=round(width * scale), height=round(height * scale))
    sample_image(pipe, request, options, images, generator_device="cpu")


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__, image_count=2)
