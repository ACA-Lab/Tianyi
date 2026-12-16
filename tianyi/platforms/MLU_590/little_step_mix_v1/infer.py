"""Run LittleStepMix v1 on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_ddim_checkpoint

CONFIG = Path(__file__).resolve().parents[3] / "models/little_step_mix_v1/config.json"


if __name__ == "__main__":
    run_cli(load_ddim_checkpoint, CONFIG, __doc__)
