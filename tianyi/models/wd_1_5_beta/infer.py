"""Generate images with Waifu Diffusion 1.5 Beta and the Anime2 VAE."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, StableDiffusionPipeline
from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
from huggingface_hub import hf_hub_download, snapshot_download
from pytorch_lightning.callbacks import ModelCheckpoint

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    torch.set_num_threads(8)
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    checkpoint = hf_hub_download(**config["vae"])
    # The training artifact stores its monitoring metadata under this Lightning callback class.
    with torch.serialization.safe_globals([ModelCheckpoint]):
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)[
            "state_dict"
        ]
    vae_config = AutoencoderKL.load_config(snapshot / "vae")
    vae = AutoencoderKL.from_config(vae_config)
    state = {
        "first_stage_model." + key: value
        for key, value in weights.items()
        if not key.startswith("loss.")
    }
    vae.load_state_dict(convert_ldm_vae_checkpoint(state, vae_config))
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot,
        vae=vae.to(torch.float16),
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
