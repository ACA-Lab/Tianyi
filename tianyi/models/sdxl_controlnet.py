"""Load the FP16 SDXL ControlNet used for the COCO-conditioned GenEval runs."""

import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline


def load_pipeline(config):
    torch.set_num_threads(4)
    options = {"torch_dtype": torch.float16, "use_safetensors": True}
    controlnet = ControlNetModel.from_pretrained(**config["controlnet"], **options)
    return StableDiffusionXLControlNetPipeline.from_pretrained(
        **config["base"], controlnet=controlnet, **options
    ).to("cuda:0")
