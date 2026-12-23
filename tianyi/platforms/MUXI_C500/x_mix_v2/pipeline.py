"""Load X-mix with the OrangeMix VAE and encode both prompts at CLIP skip 2."""

import hashlib

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.stable_diffusion import _load_embedded_pipeline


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


def load_pipeline(config, *, scheduler_class):
    base = snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        allow_patterns=[
            "model_index.json",
            "*/config.json",
            "scheduler/*.json",
            "tokenizer/*",
            "feature_extractor/*.json",
        ],
    )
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
        config=base,
        subfolder="vae",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    scheduler = scheduler_class.from_pretrained(
        base,
        subfolder="scheduler",
    )
    pipe = _load_embedded_pipeline(
        hf_hub_download(**config["checkpoint"]),
        base,
        scheduler,
        upcast_vae=False,
        vae=vae,
    )
    return pipe


def conditioning(pipe, prompt, negative_prompt, clip_skip, seed):
    device = pipe.device
    positive, _ = pipe.encode_prompt(prompt, device, 1, False, clip_skip=clip_skip)
    negative, _ = pipe.encode_prompt(
        negative_prompt, device, 1, False, clip_skip=clip_skip
    )
    return {
        "prompt_embeds": positive,
        "negative_prompt_embeds": negative,
        "generator": torch.Generator("cpu").manual_seed(seed),
    }
