"""Run the author's Genfocus deblurNet sampler on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.genfocus_deblur import infer
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    set_precision()
    return infer.load_pipeline(config, device="mlu:0")


def seed_mlu(seed):
    infer.seed_everything(seed)
    torch.mlu.manual_seed_all(seed)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(infer.edit, set_seed=seed_mlu),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
