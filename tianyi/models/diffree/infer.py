"""Add an object with Diffree's jointly sampled image and object mask."""

import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffree_sampler import (
    CFGDenoiser,
    CompVisDenoiser,
    load_model_from_config,
    sample_euler_ancestral,
)
from einops import rearrange
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from PIL import Image, ImageFilter, ImageOps

from tianyi.models.image_to_image import run_cli


@torch.no_grad()
def load_pipeline(config, *, device="cuda"):
    torch.set_num_threads(8)
    checkpoint = hf_hub_download(**config["model"])
    tokenizer = snapshot_download(
        **config["tokenizer"],
        allow_patterns=[
            "config.json",
            "merges.txt",
            "vocab.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ],
    )
    settings = OmegaConf.load("/opt/tianyi/diffree/config/generate.yaml")
    settings.model.params.cond_stage_config.params = {
        "version": tokenizer,
        "device": device,
    }
    model = load_model_from_config(settings, checkpoint).eval().to(device)
    denoiser = CompVisDenoiser(model)
    return model, denoiser, CFGDenoiser(denoiser), model.get_learned_conditioning([""])


def fit_reference(image, resolution):
    scale = resolution / max(image.size)
    scale = math.ceil(min(image.size) * scale / 64) * 64 / min(image.size)
    size = tuple(int((side * scale) // 64) * 64 for side in image.size)
    return ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)


def composite(reference, image, mask):
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = Image.fromarray(cv2.dilate(np.asarray(mask), kernel, iterations=3))
    alpha = (
        np.asarray(mask.filter(ImageFilter.GaussianBlur(radius=3))).astype(float) / 255
    )
    reference = np.asarray(reference).astype(float) / 255
    image = np.asarray(image).astype(float) / 255
    return Image.fromarray(
        ((alpha * image + (1 - alpha) * reference) * 255).astype(np.uint8)
    ).convert("RGB")


def edit(pipe, request, sampling, *, randn_like=torch.randn_like):
    model, denoiser, guided, empty_text = pipe
    with Image.open(request["image"]) as source:
        reference = fit_reference(source.convert("RGB"), sampling["resolution"])
    width, height = reference.size
    with (
        torch.no_grad(),
        torch.autocast(model.device.type, dtype=torch.float16),
        model.ema_scope(),
    ):
        text = model.get_learned_conditioning([request["prompt"]]).to(model.device)
        pixels = 2 * torch.tensor(np.array(reference)).float() / 255 - 1
        source_latent = (
            model.encode_first_stage(
                rearrange(pixels, "h w c -> 1 c h w").to(model.device)
            )
            .mode()
            .to(model.device)
        )
        conditioning = {"c_crossattn": [text], "c_concat": [source_latent]}
        empty = {
            "c_crossattn": [empty_text.to(model.device)],
            "c_concat": [torch.zeros_like(source_latent)],
        }
        sigmas = denoiser.get_sigmas(sampling["steps"]).to(model.device)
        torch.manual_seed(request["seed"])
        noisy_image = randn_like(source_latent) * sigmas[0]
        noisy_mask = randn_like(source_latent) * sigmas[0]
        image, mask, _, _ = sample_euler_ancestral(
            guided,
            noisy_image,
            noisy_mask,
            sigmas,
            height,
            width,
            noise_sampler=lambda sigma, sigma_next: randn_like(noisy_image),
            extra_args={
                "cond": conditioning,
                "uncond": empty,
                "text_cfg_scale": sampling["text_cfg_scale"],
                "image_cfg_scale": sampling["image_cfg_scale"],
            },
        )
        image = model.decode_first_stage(image)
        mask = F.interpolate(
            mask, size=(height, width), mode="bilinear", align_corners=False
        )
        mask = torch.where(mask > 0, 1, -1)
        image = 255.0 * rearrange(
            ((image + 1.0) / 2.0).clamp(0.0, 1.0), "1 c h w -> h w c"
        )
        mask = 255.0 * rearrange(
            ((mask + 1.0) / 2.0).clamp(0.0, 1.0), "1 c h w -> h w c"
        )
        mask = torch.cat([mask, mask, mask], dim=-1)
        result = composite(
            reference,
            image.to(torch.uint8).cpu().numpy(),
            mask.to(torch.uint8).cpu().numpy(),
        )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
