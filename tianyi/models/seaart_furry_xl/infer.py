"""Generate images with the SeaArt Furry XL single-file checkpoint."""

from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from huggingface_hub import snapshot_download
from transformers import CLIPTokenizer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    root = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[config["filename"], *config["tokenizers"]],
        )
    )
    base = snapshot_download(**config["base"], allow_patterns=config["base_configs"])
    checkpoint = str(root / config["filename"])
    options = {"config": base, "local_files_only": True, "torch_dtype": torch.float16}
    vae = Float32Decoder.from_single_file(checkpoint, subfolder="vae", **options)
    pipe = StableDiffusionXLPipeline.from_single_file(
        checkpoint,
        vae=vae,
        tokenizer=CLIPTokenizer.from_pretrained(
            root / "tokenizer", local_files_only=True
        ),
        tokenizer_2=CLIPTokenizer.from_pretrained(
            root / "tokenizer_2", local_files_only=True
        ),
        add_watermarker=False,
        **options,
    )
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    return pipe.to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
