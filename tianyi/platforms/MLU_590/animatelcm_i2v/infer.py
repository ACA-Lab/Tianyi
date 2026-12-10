"""Animate an image with the AnimateLCM SD 1.5 motion and spatial adapters on MLU590."""

import json
from pathlib import Path

import torch
from animatelcm.models.unet import UNet3DConditionModel
from animatelcm.pipelines.pipeline_animation import AnimationPipeline
from animatelcm.scheduler.lcm_scheduler import LCMScheduler
from animatelcm.utils.lcm_utils import convert_lcm_lora
from animatelcm.utils.util import save_videos_grid
from diffusers import AutoencoderKL
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    target = Path(snapshot_download(**config["checkpoint"]))
    base = Path(snapshot_download(**config["base"]))
    settings = OmegaConf.load("/opt/tianyi/animatelcm-i2v/configs/inference-i2v.yaml")
    vae = AutoencoderKL.from_pretrained(base / "vae")
    text_encoder = CLIPTextModel.from_pretrained(base / "text_encoder")
    tokenizer = CLIPTokenizer.from_pretrained(base / "tokenizer")
    unet = UNet3DConditionModel.from_pretrained_2d(
        str(base),
        subfolder="unet",
        unet_additional_kwargs=OmegaConf.to_container(settings.unet_additional_kwargs),
    )
    motion = torch.load(
        target / "AnimateLCM_sd15_i2v.ckpt", map_location="cpu", weights_only=True
    )
    unet.load_state_dict(motion.get("state_dict", motion), strict=False)
    unet = convert_lcm_lora(
        unet,
        str(target / "AnimateLCM_sd15_i2v_lora.safetensors"),
        alpha=config["lora_alpha"],
    )
    unet.img_encoder.motion_scale = config["motion_scale"]
    return AnimationPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=LCMScheduler(
            **OmegaConf.to_container(settings.noise_scheduler_kwargs)
        ),
    ).to("mlu:0")


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config_path = (
        Path(__file__).resolve().parents[3] / "models/animatelcm_i2v/config.json"
    )
    config = json.loads(config_path.read_text())
    set_precision()
    torch.set_num_threads(8)
    pipe = load_pipeline(config)
    # The image VAE uses one global RNG stream across the request batch.
    torch.manual_seed(42)
    with torch.inference_mode(), torch.autocast("mlu", torch.float16):
        for row in requests:
            torch.mlu.empty_cache()
            video = pipe(
                prompt=row["prompt"],
                image_path=str(row["image"]),
                generator=torch.Generator(device="mlu:0").manual_seed(row["seed"]),
                **config["sampling"],
            ).videos
            save_videos_grid(video, str(Path(row["output"]).resolve()))


if __name__ == "__main__":
    main()
