"""Generate images with IrisMix v5 on MetaX C500."""

from pathlib import Path

from diffusers import DDIMScheduler

from tianyi.models.stable_diffusion import load_embedded_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    config["checkpoint"]["filename"] = "IrisMix-v5.safetensors"
    return load_embedded_single_file(
        config, scheduler_class=DDIMScheduler, upcast_vae=False
    )


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/iris_mix_v2/config.json"
    run_cli(load_pipeline, config, __doc__)
