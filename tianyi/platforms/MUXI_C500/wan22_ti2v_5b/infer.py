"""Generate text-conditioned Wan2.2 TI2V 5B video on MetaX C500."""

from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F

from tianyi.models.wan22_ti2v_5b import infer


def project_qkv(layer, hidden_states):
    # Round each partial sum back to BF16 at the UMT5 projection boundaries.
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast("cuda", enabled=False):
            inputs = hidden_states.split(1408, dim=-1)
            weights = layer.weight.split(1408, dim=1)
            result = F.linear(inputs[0].float(), weights[0].float()).to(
                hidden_states.dtype
            )
            for x, weight in zip(inputs[1:], weights[1:]):
                partial = F.linear(x.float(), weight.float())
                result = (result.float() + partial).to(hidden_states.dtype)
            return result
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    attention = pipe.text_encoder.encoder.block[0].layer[0].SelfAttention
    for layer in (attention.q, attention.k, attention.v):
        layer.forward = MethodType(project_qkv, layer)
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=infer.write_rounded_video,
    )
