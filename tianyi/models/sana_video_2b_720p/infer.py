"""Generate text-conditioned video with SANA-Video 2B 720p."""

from pathlib import Path

import torch
from diffusers import (
    AutoencoderKLLTX2Video,
    SanaVideoPipeline,
    SanaVideoTransformer3DModel,
)
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from transformers import Gemma2Model

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(snapshot_download(**config["checkpoint"]))
    transformer = SanaVideoTransformer3DModel.from_pretrained(
        root / "transformer", torch_dtype=torch.bfloat16
    )
    encoder = Gemma2Model.from_pretrained(
        root / "text_encoder", torch_dtype=torch.bfloat16
    )
    vae = AutoencoderKLLTX2Video.from_pretrained(
        root / "vae", torch_dtype=torch.bfloat16
    )
    pipe = SanaVideoPipeline.from_pretrained(
        root,
        transformer=transformer,
        text_encoder=encoder,
        vae=vae,
        torch_dtype=torch.bfloat16,
    )
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
