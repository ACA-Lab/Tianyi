"""Run LibreFLUX with rotary embeddings computed on CPU."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.libreflux import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_pipeline(config):
    pipe = infer.load_pipeline(config, device="npu:0")
    embed = pipe.transformer.pos_embed.forward

    def rotary(ids):
        return embed(ids.cpu()).to(ids.device)

    pipe.transformer.pos_embed.forward = rotary
    return pipe


if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        run_cli(
            load_pipeline,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
            generate=partial(infer.generate, device=torch.device("npu:0")),
        )
