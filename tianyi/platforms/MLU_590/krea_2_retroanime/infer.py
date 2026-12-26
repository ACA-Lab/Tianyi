"""Generate an image with Krea's Retroanime adapter on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo_pipeline import load_pipeline

CONFIG = Path(__file__).resolve().parents[3] / "models/krea_2_retroanime/config.json"

if __name__ == "__main__":
    torch.set_num_threads(4)
    run_cli(partial(load_pipeline, adapter_name="retroanime"), CONFIG, __doc__)
