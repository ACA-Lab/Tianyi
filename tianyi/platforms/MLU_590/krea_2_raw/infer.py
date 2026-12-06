"""Generate images with Krea 2 Raw on one MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import Krea2Pipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/krea_2_raw/config.json"
COMPONENTS = (
    "model_index.json",
    "scheduler/*",
    "text_encoder/*",
    "tokenizer/*",
    "transformer/*",
    "vae/*",
)


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    snapshot = snapshot_download(
        repo_id=checkpoint["repo_id"],
        revision=checkpoint["revision"],
        allow_patterns=COMPONENTS,
    )
    pipe = Krea2Pipeline.from_pretrained(
        snapshot, torch_dtype=torch.float16, local_files_only=True
    )
    pipe.text_encoder.to(torch.float16)
    pipe.transformer.to(torch.float16)
    pipe.vae.float()
    decode = pipe.vae.decode

    def decode_float32(latents, *args, **kwargs):
        return decode(latents.float(), *args, **kwargs)

    pipe.vae.decode = decode_float32
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
