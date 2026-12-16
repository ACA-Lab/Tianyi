"""Edit rooms with the segmentation ControlNet on MetaX C500."""

from pathlib import Path

import torch
from diffusers import ControlNetModel, UniPCMultistepScheduler
from huggingface_hub import snapshot_download
from stable_diffusion_controlnet_inpaint_img2img import (
    StableDiffusionControlNetInpaintImg2ImgPipeline,
)
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation

from tianyi.models.controlnet_seg_room import infer
from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    controlnet = ControlNetModel.from_pretrained(
        snapshot_download(**config["controlnet"]), torch_dtype=torch.float16
    )
    # Keep Diffusers' PyTorch attention processor on MACA.
    pipe = StableDiffusionControlNetInpaintImg2ImgPipeline.from_pretrained(
        snapshot_download(**config["inpainting"]),
        controlnet=controlnet,
        safety_checker=None,
        torch_dtype=torch.float16,
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    segmentation = snapshot_download(**config["segmentation"])
    processor = AutoImageProcessor.from_pretrained(segmentation)
    segmenter = UperNetForSemanticSegmentation.from_pretrained(segmentation)
    return pipe.to("cuda"), processor, segmenter


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
