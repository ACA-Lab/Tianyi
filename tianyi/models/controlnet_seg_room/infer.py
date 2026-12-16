"""Edit an image using the room segmentation ControlNet."""

from pathlib import Path

import numpy as np
import torch
from colors import ade_palette
from diffusers import ControlNetModel, UniPCMultistepScheduler
from helpers import convolution, postprocess_image_masking
from huggingface_hub import snapshot_download
from PIL import Image
from stable_diffusion_controlnet_inpaint_img2img import (
    StableDiffusionControlNetInpaintImg2ImgPipeline,
)
from transformers import AutoImageProcessor, UperNetForSemanticSegmentation

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda", scheduler=UniPCMultistepScheduler):
    controlnet = ControlNetModel.from_pretrained(
        snapshot_download(**config["controlnet"]), torch_dtype=torch.float16
    )
    pipe = StableDiffusionControlNetInpaintImg2ImgPipeline.from_pretrained(
        snapshot_download(**config["inpainting"]),
        controlnet=controlnet,
        safety_checker=None,
        torch_dtype=torch.float16,
    )
    pipe.scheduler = scheduler.from_config(pipe.scheduler.config)
    if device == "cuda":
        pipe.enable_xformers_memory_efficient_attention()
    segmentation = snapshot_download(**config["segmentation"])
    processor = AutoImageProcessor.from_pretrained(segmentation)
    segmenter = UperNetForSemanticSegmentation.from_pretrained(segmentation)

    return pipe.to(device), processor, segmenter


@torch.inference_mode()
def edit(pipeline, request, sampling, *, generator_device="cuda"):
    pipe, processor, segmenter = pipeline
    with Image.open(request["image"]) as source:
        image = source.convert("RGB").resize((512, 512))
    pixel_values = processor(image, return_tensors="pt").pixel_values
    segmentation = processor.post_process_semantic_segmentation(
        segmenter(pixel_values), target_sizes=[image.size[::-1]]
    )[0]
    colors = np.asarray(ade_palette(), dtype=np.uint8)
    control = Image.fromarray(colors[segmentation.numpy()])

    # The author's default selects every color in the segmentation.
    mask = Image.new("RGB", image.size, "white")
    result = pipe(
        prompt=request["prompt"],
        image=image,
        mask_image=mask,
        controlnet_conditioning_image=control,
        generator=[
            torch.Generator(device=generator_device).manual_seed(request["seed"])
        ],
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    postprocess_image_masking(result, image, convolution(mask)).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
