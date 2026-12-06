"""Generate images with the MagicalMix v2 Softer preset."""

import hashlib
from functools import partial
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    EulerAncestralDiscreteScheduler,
    StableDiffusionImg2ImgPipeline,
)
from huggingface_hub import hf_hub_download
from torch.nn.functional import interpolate

from tianyi.models.stable_diffusion import load_sd15_single_file, sd15_config_directory
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


class LightningCheckpoint:
    """Stand-in for the unused callback in the published VAE checkpoint."""


def load_legacy_weights(source, sha256):
    path = hf_hub_download(**source)
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(8 << 20):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise ValueError(f"Unexpected SHA-256 for {source['filename']}")
    return torch.load(path, map_location="cpu", weights_only=True)


def load_pipeline(config, device="cuda:0"):
    vae_source = config["vae"].copy()
    vae_sha256 = vae_source.pop("sha256")
    callback = (
        LightningCheckpoint,
        "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
    )
    with torch.serialization.safe_globals([callback]):
        vae_weights = load_legacy_weights(vae_source, vae_sha256)["state_dict"]
    vae = AutoencoderKL.from_single_file(
        vae_weights,
        config=sd15_config_directory(),
        subfolder="vae",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe = load_sd15_single_file(
        config,
        device=device,
        scheduler_class=EulerAncestralDiscreteScheduler,
        upcast_vae=False,
        vae=vae,
    )
    pipe.load_textual_inversion(
        hf_hub_download(**config["easy_negative"]), token="EasyNegative"
    )
    bad_prompt = config["bad_prompt"].copy()
    embedding = load_legacy_weights(bad_prompt, bad_prompt.pop("sha256"))
    (tensor,) = embedding["string_to_param"].values()
    pipe.load_textual_inversion(tensor.contiguous(), token="bad_prompt_version2")
    return pipe


@torch.inference_mode()
def generate(
    pipe,
    prompt,
    *,
    seed,
    negative_prompt,
    clip_skip,
    hires_scale,
    hires_steps,
    hires_strength,
    **sampling,
):
    device = pipe.device
    positive, _ = pipe.encode_prompt(prompt, device, 1, False, clip_skip=clip_skip)
    negative, _ = pipe.encode_prompt(
        negative_prompt, device, 1, False, clip_skip=clip_skip
    )
    conditioning = {
        "prompt_embeds": positive,
        "negative_prompt_embeds": negative,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }
    latents = pipe(**conditioning, **sampling, output_type="latent").images
    return StableDiffusionImg2ImgPipeline.from_pipe(pipe)(
        **conditioning,
        image=interpolate(latents, scale_factor=hires_scale, mode="bilinear"),
        guidance_scale=sampling["guidance_scale"],
        strength=hires_strength,
        num_inference_steps=round(hires_steps / hires_strength),
    ).images[0]


def main(device="cuda:0"):
    run_cli(partial(load_pipeline, device=device), CONFIG, __doc__, generate=generate)


if __name__ == "__main__":
    main()
