"""Generate images with Monetico on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.monetico.sampling import token_sampler
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_monetico(config, *, draw):
    prepare_runtime()
    sys.modules["flash_attn"] = None
    from tianyi.models.monetico.infer import load_pipeline

    torch.set_num_threads(4)
    pipe = load_pipeline(config, device="mlu:0")
    pipe.scheduler.multinomial = draw
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    with token_sampler() as draw:
        run_cli(
            partial(load_monetico, draw=draw), models / "monetico/config.json", __doc__
        )
