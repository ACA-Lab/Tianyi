"""Load verified SD 1.5 preset assets and encode prompts at the requested CLIP layer."""

import hashlib

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_sd15_single_file, sd15_config_directory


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


def load_pipeline(config, *, scheduler_class, device="cuda:0"):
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
        scheduler_class=scheduler_class,
        upcast_vae=False,
        vae=vae,
        device="cpu",
    )
    for token, source in config["embeddings"].items():
        source = source.copy()
        sha256 = source.pop("sha256", None)
        if sha256 is not None:
            weights = load_legacy_weights(source, sha256)
            (tensor,) = weights["string_to_param"].values()
            embedding = tensor.contiguous()
        else:
            embedding = hf_hub_download(**source)
        pipe.load_textual_inversion(embedding, token=token)
    return pipe.to(device)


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
