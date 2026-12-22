"""Generate images with HDM XUT on a MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.hdm_xut_340m_anime import infer
from tianyi.platforms.MUXI_C500.hdm_xut_340m_anime.tread import TreadOrder


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # TREAD uses one random stream across the batch, independent of the noise seeds.
    pipe.tread_order = TreadOrder(seed=42)
    return pipe


def generate(pipe, prompt, **sampling):
    with patch.object(torch, "randperm", pipe.tread_order):
        return infer.generate(pipe, prompt, **sampling)


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
