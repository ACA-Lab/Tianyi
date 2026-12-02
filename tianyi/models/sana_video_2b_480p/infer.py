"""Generate text-conditioned video with SANA-Video 2B 480p."""

from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, SanaVideoPipeline, SanaVideoTransformer3DModel
from huggingface_hub import snapshot_download
from transformers import Gemma2Model

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    torch.set_num_threads(8)
    root = Path(snapshot_download(**config["checkpoint"]))
    transformer = SanaVideoTransformer3DModel.from_pretrained(
        root / "transformer", torch_dtype=torch.bfloat16
    )
    encoder = Gemma2Model.from_pretrained(
        root / "text_encoder", torch_dtype=torch.bfloat16
    )
    vae = AutoencoderKLWan.from_pretrained(root / "vae", torch_dtype=torch.float32)
    pipe = SanaVideoPipeline.from_pretrained(
        root,
        transformer=transformer,
        text_encoder=encoder,
        vae=vae,
        torch_dtype=torch.bfloat16,
    )
    pipe.vae.enable_tiling(tile_sample_min_width=512, tile_sample_min_height=512)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
