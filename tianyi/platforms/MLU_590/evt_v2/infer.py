"""Generate images with Evt V2 on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import load_with_centered_group_norm

CONFIG = Path(__file__).resolve().parents[3] / "models/evt_v2/config.json"


if __name__ == "__main__":
    run_cli(partial(load_with_centered_group_norm, upcast_vae=True), CONFIG, __doc__)
