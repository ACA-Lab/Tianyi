"""Run LTX-Video 0.9.1 with model CPU offload on Ascend 910B."""

from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from diffusers.models.normalization import RMSNorm
from diffusers.models.transformers import transformer_ltx

from tianyi.models.ltx_video_0_9_1 import infer
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.Ascend_910B.attention import attention
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.normalization import rms_norm


def ltx_attention(
    q, k, v, *, attn_mask, dropout_p, is_causal, backend, parallel_config
):
    if dropout_p or is_causal or backend is not None or parallel_config is not None:
        raise ValueError("Expected single-device LTX inference attention")

    # Slice queries only. Each video token attends to all 6,930 keys.
    if attn_mask is None:
        query, key, value = (x.transpose(1, 2).contiguous().float() for x in (q, k, v))
        output = torch.empty_like(q)
        for start in range(0, q.size(1), 256):
            part = query[:, :, start : start + 256]
            result = attention(part, key, value, None, None)
            output[:, start : start + 256] = result.transpose(1, 2).to(q.dtype)
        return output

    key, value = (x.transpose(1, 2).contiguous() for x in (k, v))
    pieces = []
    for start in range(0, q.size(1), 1024):
        query = q[:, start : start + 1024].transpose(1, 2).contiguous()
        mask = (
            attn_mask
            if attn_mask.size(-2) == 1
            else attn_mask[:, :, start : start + 1024]
        )
        result = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask.contiguous()
        )
        pieces.append(result.transpose(1, 2))
    return torch.cat(pieces, dim=1)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # The fused NPU kernel requires a scale, which these RMSNorms omit.
    for model in (pipe.transformer, pipe.vae.decoder):
        for layer in model.modules():
            if (
                isinstance(layer, RMSNorm)
                and layer.weight is None
                and layer.bias is None
            ):
                layer.forward = MethodType(rms_norm, layer)
    return pipe


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = False
    config = Path(infer.__file__).with_name("config.json")
    with (
        cpu_generator(),
        patch.object(transformer_ltx, "dispatch_attention_fn", ltx_attention),
    ):
        run_cli(load_pipeline, config, device="npu:0")
