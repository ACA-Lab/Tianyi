"""Generate images with Z-Image De-Turbo on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.models.z_image_de_turbo.infer import load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.z_image_rope import install_complex_cpu

if __name__ == "__main__":
    torch.set_num_threads(8)
    set_precision()
    install_complex_cpu()
    config = Path(__file__).resolve().parents[3] / "models/z_image_de_turbo/config.json"
    run_cli(partial(load_pipeline, device="mlu:0"), config, __doc__)
