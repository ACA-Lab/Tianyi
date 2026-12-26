"""Edit one RGB reference with FLUX.2 Klein on Ascend 910B."""

from pathlib import Path

import torch

from tianyi.models.flux2_klein.model import edit, load_pipeline
from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import klein_latents


class RotaryEmbedding(torch.nn.Module):
    """Compute positional frequencies in FP64 on the CPU."""

    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, ids):
        return tuple(value.to(ids.device) for value in self.embedding(ids.cpu()))


def load(config):
    pipe = load_pipeline(config, device="npu:0")
    pipe.transformer.pos_embed = RotaryEmbedding(pipe.transformer.pos_embed)
    return pipe


def edit_image(pipe, request, sampling):
    params = {**sampling, "latents": klein_latents(request["seed"])}
    edit(pipe, request, params, generator_device="npu:0")


def main(name):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    run_cli(load, edit_image, config, __doc__)
