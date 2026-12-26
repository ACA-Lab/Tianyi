"""Generate a 1024 × 1024 image with FLUX.1 Schnell on MetaX C500."""

from pathlib import Path

import torch
from torch.overrides import TorchFunctionMode

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/flux_1_schnell/config.json"


class T5AttentionProducts(TorchFunctionMode):
    """Round the first block's QK and attention-value products back to BF16."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.matmul:
            left, right = args
            return torch.matmul(left.float(), right.float()).to(left.dtype)
        return func(*args, **(kwargs or {}))


def load_schnell(config):
    pipe = load_pipeline({**config, "cpu_offload": False})
    attention = pipe.text_encoder_2.encoder.block[0].layer[0].SelfAttention
    forward = attention.forward

    def attend(*args, **kwargs):
        with T5AttentionProducts():
            return forward(*args, **kwargs)

    attention.forward = attend
    return pipe


if __name__ == "__main__":
    run_cli(load_schnell, CONFIG, __doc__)
