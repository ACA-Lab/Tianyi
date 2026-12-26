"""Edit a single reference with FireRed Image Edit 1.1."""

from pathlib import Path

from diffusers import QwenImageEditPlusPipeline
from huggingface_hub import snapshot_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_image_edit_2511.infer import edit
from tianyi.models.qwen_quanto import load_pipeline as load_quanto_pipeline


def load_pipeline(config, *, device="cuda"):
    base = snapshot_download(**config["base"])
    pipe = load_quanto_pipeline(base, QwenImageEditPlusPipeline)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
