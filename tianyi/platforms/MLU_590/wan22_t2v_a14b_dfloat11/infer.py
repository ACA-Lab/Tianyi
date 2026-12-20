"""Generate Wan2.2 videos with both DFloat11 experts on MLU590."""

import math
from pathlib import Path
from unittest.mock import patch

import torch
from torch.linalg import solve

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def attention(
    query, key, value, attn_mask, dropout_p, is_causal, backend, parallel_config
):
    import torch_mlu_ops

    if attn_mask is not None or dropout_p or is_causal or parallel_config is not None:
        raise ValueError("Wan requires unmasked, non-causal attention on a single MLU")
    batch, length, heads, dim = query.shape
    context = key.size(1)
    offsets = torch.arange(batch + 1, dtype=torch.int32, device=query.device)
    cu_q, cu_k = offsets * length, offsets * context
    output = torch.empty_like(query)
    # Keep all 81 frames in context and limit the flash workspace to four heads.
    for start in range(0, heads, 4):
        count = min(4, heads - start)
        q, k, v = (
            x[:, :, start : start + count].reshape(-1, count, dim).contiguous()
            for x in (query, key, value)
        )
        result = torch_mlu_ops.flash_attention(
            q=q,
            k=k,
            v=v,
            cu_seq_lens_q=cu_q,
            cu_seq_lens_kv=cu_k,
            max_seq_len_q=length,
            max_seq_len_kv=context,
            softmax_scale=1.0 / math.sqrt(dim),
            return_lse=False,
            out_dtype=query.dtype,
            is_causal=False,
            out=None,
            alibi_slope=None,
            attn_bias=None,
            window_size_left=-1,
            window_size_right=-1,
            compute_dtype=query.dtype,
        )
        if isinstance(result, tuple):
            result = result[0]
        output[:, :, start : start + count] = result.reshape(batch, length, count, dim)
    return output


def solve_coefficients(matrix, rhs):
    if matrix.device.type != "mlu" or matrix.shape != (2, 2) or rhs.shape != (2,):
        return solve(matrix, rhs)
    a, b = matrix[0]
    c, d = matrix[1]
    det = a * d - b * c
    return torch.stack(
        ((d * rhs[0] - b * rhs[1]) / det, (a * rhs[1] - c * rhs[0]) / det)
    )


def load_pipeline(config):
    from tianyi.models.wan22_t2v_a14b_dfloat11.infer import load_pipeline as load_wan

    pipe = load_wan(config)
    scheduler = pipe.scheduler
    scheduler.multistep_uni_c_bh_update = patch(
        "torch.linalg.solve", solve_coefficients
    )(scheduler.multistep_uni_c_bh_update)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    model = Path(__file__).resolve().parents[3] / "models/wan22_t2v_a14b_dfloat11"
    with patch(
        "diffusers.models.transformers.transformer_wan.dispatch_attention_fn", attention
    ):
        run_cli(
            load_pipeline,
            model / "config.json",
            save_video=write_rounded_video,
            offload_device="mlu:0",
        )
