"""Generate images with Openjourney LoRA on MLU590."""

from pathlib import Path

from diffusers import PNDMScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion import load_single_file
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    pipe = load_single_file(
        config, device="mlu:0", scheduler_class=PNDMScheduler, upcast_vae=True
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    return pipe


if __name__ == "__main__":
    set_precision()
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "openjourney_lora/config.json", __doc__)
