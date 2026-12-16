"""Run LittleStepMix v1 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/little_step_mix_v1/config.json"


def load_pipeline(config):
    prepare_runtime()
    from diffusers import DDIMScheduler

    from tianyi.models.stable_diffusion import load_embedded_single_file

    return load_embedded_single_file(
        config, scheduler_class=DDIMScheduler, upcast_vae=False, device="mlu:0"
    )


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
