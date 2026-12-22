"""Generate images with the four-step TCD LoRA for SDXL."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config, *, device="cuda:0"):
    pipe = load_sdxl(config, device=device)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
