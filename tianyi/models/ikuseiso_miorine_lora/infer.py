"""Generate images with ikuseiso's Miorine Rembran LoRA on SD 1.5."""

from pathlib import Path

from diffusers import PNDMScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, device="cuda:0"):
    pipe = load_single_file(
        config, device="cpu", scheduler_class=PNDMScheduler, upcast_vae=True
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
