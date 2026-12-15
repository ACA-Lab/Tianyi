"""Generate time-lapse videos with MagicTime on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from transformers import CLIPTextModel, CLIPTokenizer
from utils.pipeline_magictime import MagicTimePipeline
from utils.unet import UNet3DConditionModel
from utils.util import load_weights

from tianyi.models.magictime.infer import BASE, COMPONENTS, CONFIG, PRESET, save_video
from tianyi.models.video_diffusion import read_requests


def load_model(architecture):
    revision = json.loads(CONFIG.read_text())["revision"]
    source = Path(
        snapshot_download(
            "BestWishYsh/MagicTime", revision=revision, allow_patterns=COMPONENTS
        )
    )
    base = str(source / BASE)
    # Keep the author's native attention on MACA, without the CUDA xFormers kernels.
    pipeline = MagicTimePipeline(
        tokenizer=CLIPTokenizer.from_pretrained(base, subfolder="tokenizer"),
        text_encoder=CLIPTextModel.from_pretrained(
            base, subfolder="text_encoder"
        ).cuda(),
        vae=AutoencoderKL.from_pretrained(base, subfolder="vae").cuda(),
        unet=UNet3DConditionModel.from_pretrained_2d(
            base,
            subfolder="unet",
            unet_additional_kwargs=OmegaConf.to_container(
                architecture.unet_additional_kwargs
            ),
        ).cuda(),
        scheduler=DDIMScheduler(**architecture.noise_scheduler_kwargs),
    ).to("cuda")
    weights = source / "Magic_Weights"
    return load_weights(
        pipeline,
        motion_module_path=str(source / "Base_Model/motion_module/motion_module.ckpt"),
        dreambooth_model_path=str(source / "DreamBooth/RcnzCartoon.safetensors"),
        magic_adapter_s_path=str(weights / "magic_adapter_s/magic_adapter_s.ckpt"),
        magic_adapter_t_path=str(weights / "magic_adapter_t"),
        magic_text_encoder_path=str(weights / "magic_text_encoder"),
    ).to("cuda")


if __name__ == "__main__":
    requests = read_requests(__doc__)
    preset, architecture = OmegaConf.load(PRESET)
    torch.manual_seed(214)
    pipe = load_model(architecture)
    for request in requests:
        save_video(
            pipe, preset, request["prompt"], request["seed"], Path(request["output"])
        )
