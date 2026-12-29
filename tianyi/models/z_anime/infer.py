"""Generate images with the BF16 Z-Anime pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import ZImagePipeline
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    source = Path(snapshot_download(**config["checkpoint"]))
    pipeline = source / "diffusers"
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    with TemporaryDirectory() as tmp:
        encoder_dir = Path(tmp)
        for name in ("config.json", "generation_config.json"):
            (encoder_dir / name).symlink_to(pipeline / "text_encoder" / name)
        (encoder_dir / "model.safetensors").symlink_to(
            source / config["text_encoder_file"]
        )
        encoder = AutoModelForCausalLM.from_pretrained(encoder_dir, **options)
    return ZImagePipeline.from_pretrained(pipeline, text_encoder=encoder, **options).to(
        device
    )


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
