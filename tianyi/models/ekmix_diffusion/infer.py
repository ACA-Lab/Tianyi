"""Generate images with Ekmix Diffusion."""

from pathlib import Path

from transformers import CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.stable_diffusion import load_pipeline as load_stable_diffusion
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    sd15 = download_files(**config["tokenizer"])
    tokenizer = CLIPTokenizer.from_pretrained(
        sd15, subfolder="tokenizer", local_files_only=True
    )
    return load_stable_diffusion(config, device=device, tokenizer=tokenizer)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
