"""Single-device SeedVR2 restoration with the A100 scaled-dot-product attention implementation."""

import datetime
import math
from pathlib import Path

import numpy as np
import torch
from common.config import load_config
from common.distributed import get_device, init_torch
from common.seed import set_seed
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from PIL import Image
from projects.inference_seedvr2_3b import generation_step
from projects.video_diffusion_sr.infer import VideoDiffusionInfer
from torchvision.transforms.functional import normalize

ROOT = Path("/opt/tianyi/seedvr2")


def load(config, checkpoint):
    hub = {"repo_id": config["repo_id"], "revision": config["revision"]}
    dit = hf_hub_download(filename=checkpoint, **hub)
    vae = hf_hub_download(filename="ema_vae.pth", **hub)
    settings = load_config(str(ROOT / config["architecture"] / "main.yaml"))
    OmegaConf.set_readonly(settings, False)
    settings.vae.checkpoint = vae
    runner = VideoDiffusionInfer(settings)
    init_torch(cudnn_benchmark=False, timeout=datetime.timedelta(hours=1))
    runner.configure_dit_model(device="cpu", checkpoint=dit)
    dtype = getattr(torch, config["dit_dtype"]) if "dit_dtype" in config else None
    runner.dit.to(device=get_device(), dtype=dtype)
    runner.configure_vae_model()
    runner.vae.set_memory_limit(**settings.vae.memory_limit)
    settings.diffusion.cfg.scale, settings.diffusion.cfg.rescale = 1.0, 0.0
    settings.diffusion.timesteps.sampling.steps = 1
    runner.configure_diffusion()
    embeddings = {
        f"texts_{sign}": [
            torch.load(
                ROOT / f"{sign}_emb.pt", map_location=get_device(), weights_only=True
            )
        ]
        for sign in ("pos", "neg")
    }
    return runner, embeddings


def restore(model, frames, seed):
    runner, text = model
    set_seed(seed, same_across_ranks=True)
    rgb = np.stack([np.asarray(frame.convert("RGB")) for frame in frames])
    pixels = (torch.from_numpy(rgb).permute(0, 3, 1, 2) / 255).to(get_device())
    size = 4 * math.sqrt(frames[0].width * frames[0].height)
    pixels = NaResize(resolution=size, mode="area", downsample_only=False)(
        pixels
    ).clamp(0, 1)
    pixels = DivisibleCrop((16, 16))(pixels)
    video = normalize(pixels, [0.5], [0.5]).permute(1, 0, 2, 3)
    runner.dit.cpu()
    runner.vae.to(get_device())
    latents = runner.vae_encode([video])
    runner.vae.cpu()
    runner.dit.to(get_device())
    sample = generation_step(runner, text, latents)[0]
    runner.dit.cpu()
    sample = sample[: len(frames)].cpu().permute(0, 2, 3, 1)
    images = (
        sample.clamp(-1, 1)
        .mul_(0.5)
        .add_(0.5)
        .mul_(255)
        .round()
        .to(torch.uint8)
        .numpy()
    )
    return [Image.fromarray(image) for image in images]
