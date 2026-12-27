"""Generate images with Freepik and fal’s F-Lite diffusion transformer."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL
from f_lite import DiT, FLitePipeline
from huggingface_hub import snapshot_download
from transformers import T5EncoderModel, T5TokenizerFast

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    pipe = FLitePipeline(
        dit_model=DiT.from_pretrained(snapshot / "dit_model", **options),
        vae=AutoencoderKL.from_pretrained(snapshot / "vae", **options),
        text_encoder=T5EncoderModel.from_pretrained(
            snapshot / "text_encoder", **options
        ),
        tokenizer=T5TokenizerFast.from_pretrained(
            snapshot / "tokenizer", local_files_only=True
        ),
    )
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
