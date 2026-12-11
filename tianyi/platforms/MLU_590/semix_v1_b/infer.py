"""Generate images with SEmix V1 B on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from diffusers import DDIMScheduler

    from tianyi.models.stable_diffusion import load_embedded_single_file

    set_precision()
    return load_embedded_single_file(
        config, scheduler_class=DDIMScheduler, upcast_vae=True, device="mlu:0"
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "semix_v1_b/config.json", __doc__)
