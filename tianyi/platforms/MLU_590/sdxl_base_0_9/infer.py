"""Run SDXL Base 0.9 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.stable_diffusion_xl import load_pipeline as load_sdxl


def load_pipeline(config):
    scheduler = {
        "class": "EulerDiscreteScheduler",
        "settings": {
            "beta_start": 0.00085,
            "beta_end": 0.012,
            "beta_schedule": "scaled_linear",
            "timestep_spacing": "leading",
            "steps_offset": 1,
        },
    }
    return load_sdxl(
        {**config, "scheduler": scheduler}, scheduler=None, upcast_vae=True
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "sdxl_base_0_9" / "config.json", __doc__)
