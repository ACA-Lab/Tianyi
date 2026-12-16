"""Animate a reference image with the Wan 2.1 Diffusers pipeline."""

import json
import math
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPVisionModel

from tianyi.models.video_diffusion import read_requests


def load_pipeline(config, *, device="cuda", prepare_vae=None):
    checkpoint = snapshot_download(**config["checkpoint"])
    vae = AutoencoderKLWan.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.float32
    )
    image_encoder = CLIPVisionModel.from_pretrained(
        checkpoint, subfolder="image_encoder", torch_dtype=torch.float32
    )
    pipe = WanImageToVideoPipeline.from_pretrained(
        checkpoint,
        vae=vae,
        image_encoder=image_encoder,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    if config["offload"] == "block":
        pipe.enable_group_offload(
            onload_device=torch.device(device),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=False,
            low_cpu_mem_usage=True,
        )
    else:
        pipe.enable_model_cpu_offload(device=device)
    if prepare_vae is not None:
        prepare_vae(vae, checkpoint)
    return pipe


def prepare_image(source, area, grid):
    with Image.open(source) as original:
        image = original.convert("RGB")
    aspect = image.height / image.width
    height = round(math.sqrt(area * aspect)) // grid * grid
    width = round(math.sqrt(area / aspect)) // grid * grid
    return image.resize((width, height), Image.Resampling.BICUBIC)


@torch.inference_mode()
def run_cli(config_path, description, *, device="cuda", prepare_vae=None):
    requests = read_requests(description, image_conditioned=True)
    config = json.loads(config_path.read_text())
    pipe = load_pipeline(config, device=device, prepare_vae=prepare_vae)
    grid = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
    for row in requests:
        image = prepare_image(row["image"], config["max_area"], grid)
        generator = torch.Generator("cpu").manual_seed(row["seed"])
        frames = pipe(
            image=image,
            prompt=row["prompt"],
            height=image.height,
            width=image.width,
            generator=generator,
            **config["sampling"],
        ).frames[0]
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])
