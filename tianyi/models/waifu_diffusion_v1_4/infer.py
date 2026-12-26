"""Generate images with the Waifu Diffusion v1.4 E1 checkpoint."""

from pathlib import Path

from diffusers import PNDMScheduler
from transformers import CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    tokenizer_dir = download_files(**config["tokenizer"]) / "tokenizer"
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    return load_embedded_single_file(
        config, scheduler_class=PNDMScheduler, tokenizer=tokenizer, device=device
    )


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
