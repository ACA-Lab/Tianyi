"""Generate four-step T2V-Turbo VC2 videos on MetaX C500."""

import json
from types import MethodType

import torch
from lvdm.modules.attention import TemporalTransformer

from tianyi.models.t2v_turbo_vc2.infer import MODEL, generate, load_pipeline
from tianyi.models.video_diffusion import read_requests


def temporal_norm(layer, x):
    # Match the BF16 statistics saved by A100 GroupNorm after FP32 reduction.
    batch, channels = x.shape[:2]
    groups = layer.num_groups
    values = x.contiguous().float()
    variance, mean = torch.var_mean(values.view(batch, groups, -1), dim=2, correction=0)
    mean = mean.bfloat16().float().unsqueeze(-1)
    inv_std = (variance + layer.eps).rsqrt().bfloat16().float().unsqueeze(-1)
    scale = inv_std * layer.weight.float().view(1, groups, -1)
    bias = layer.bias.float().view(1, groups, -1) - mean * scale
    shape = (batch, channels, 1, 1, 1)
    return torch.addcmul(bias.reshape(shape), scale.reshape(shape), values).bfloat16()


def masked_attention(module, args, kwargs):
    # OpenCLIP needs the explicit attention path for the causal mask on MACA.
    kwargs["need_weights"] = True


def main():
    requests = read_requests(__doc__)
    config = json.loads((MODEL / "config.json").read_text())
    pipe = load_pipeline(config)
    for block in pipe.text_encoder.model.transformer.resblocks:
        block.attn.register_forward_pre_hook(masked_attention, with_kwargs=True)
    for block in pipe.unet.modules():
        if isinstance(block, TemporalTransformer):
            block.norm.forward = MethodType(temporal_norm, block.norm)
    generate(pipe, requests, config["sampling"])


if __name__ == "__main__":
    main()
