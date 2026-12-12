"""Restore image detail with ControlNet Tile and native SDPA on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import ControlNetModel, StableDiffusionPipeline
from diffusers.loaders.single_file_utils import create_diffusers_clip_model_from_ldm
from huggingface_hub import snapshot_download
from safetensors import safe_open
from stable_diffusion_controlnet_img2img import StableDiffusionControlNetImg2ImgPipeline
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.controlnet_sd15_tile import infer as tile
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files

MODEL_DIR = Path(tile.__file__).parent


def load_pipeline(config):
    base_source = json.loads(
        (MODEL_DIR.parent / "sd15_controlnet/base.json").read_text()
    )
    base_files = download_files(**base_source["base"])
    checkpoint = base_files / "v1-5-pruned-emaonly.safetensors"
    clip_files = download_files(**config["clip_metadata"])
    with safe_open(str(checkpoint), framework="pt", device="cpu") as source:
        clip_state = {
            k: source.get_tensor(k)
            for k in source.keys()
            if k.startswith("cond_stage_model.transformer.")
        }
    encoder = create_diffusers_clip_model_from_ldm(
        CLIPTextModel,
        clip_state,
        config=str(clip_files / "text_encoder"),
        subfolder="",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        clip_files / "tokenizer", local_files_only=True
    )
    control = ControlNetModel.from_pretrained(
        **config["control"], torch_dtype=torch.float16, use_safetensors=False
    )
    base = StableDiffusionPipeline.from_single_file(
        str(checkpoint),
        config=snapshot_download(**base_source["config"]),
        original_config_file=str(base_files / "v1-inference.yaml"),
        text_encoder=encoder,
        tokenizer=tokenizer,
        safety_checker=None,
        feature_extractor=None,
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    return StableDiffusionControlNetImg2ImgPipeline(
        vae=base.vae,
        text_encoder=encoder,
        tokenizer=tokenizer,
        unet=base.unet,
        controlnet=control,
        scheduler=base.scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, tile.edit, MODEL_DIR / "config.json", __doc__)
