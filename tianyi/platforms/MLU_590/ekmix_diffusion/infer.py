"""Generate an image with Ekmix Diffusion on MLU590."""

from transformers import CLIPTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.stable_diffusion import load_pipeline as load_stable_diffusion
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion import MODELS


def load_pipeline(config):
    # Ekmix omits the tokenizer. Use the same SD 1.5 files as the A100 pipeline.
    sd15 = download_files(**config["tokenizer"])
    tokenizer = CLIPTokenizer.from_pretrained(
        sd15, subfolder="tokenizer", local_files_only=True
    )
    return load_stable_diffusion(config, device="mlu:0", tokenizer=tokenizer)


if __name__ == "__main__":
    run_cli(load_pipeline, MODELS / "ekmix_diffusion/config.json", __doc__)
