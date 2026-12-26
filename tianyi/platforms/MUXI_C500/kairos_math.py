"""Single-card reference kernels for the frozen Kairos video route."""

import torch
from torch.nn import functional as F


def windowed_attention(query, key, value, window, block_size=512):
    """Preserve the FlashAttention centered window with bounded score buffers."""
    left, right = window
    if (left, right) == (-1, -1):
        return F.scaled_dot_product_attention(query, key, value)
    if min(left, right) < 0:
        raise ValueError(
            "Partially unbounded attention is outside the frozen Kairos path"
        )
    output = []
    query_count, key_count = query.shape[-2], key.shape[-2]
    offset = key_count - query_count
    for start in range(0, query_count, block_size):
        stop = min(start + block_size, query_count)
        key_start = max(0, start + offset - left)
        key_stop = min(key_count, stop + offset + right)
        if key_start >= key_stop:
            output.append(torch.zeros_like(query[..., start:stop, :]))
            continue
        qi = torch.arange(start + offset, stop + offset, device=query.device)[:, None]
        ki = torch.arange(key_start, key_stop, device=query.device)[None, :]
        keep = (ki >= qi - left) & (ki <= qi + right)
        output.append(
            F.scaled_dot_product_attention(
                query[..., start:stop, :],
                key[..., key_start:key_stop, :],
                value[..., key_start:key_stop, :],
                attn_mask=keep,
            )
        )
    return torch.cat(output, dim=-2)


def _normalized_operand(x):
    x_fp32 = x.float()
    return (x_fp32 * torch.rsqrt(x_fp32.square().sum(-1, keepdim=True) + 1e-6)).to(
        x.dtype
    )


def gated_delta_rule(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    cu_seqlens=None,
    use_qk_l2norm_in_kernel=False,
    chunk_size=64,
):
    """Solve one causal block at a time, retaining the original recurrent state."""
    if cu_seqlens is not None:
        raise ValueError("Packed sequences are outside the frozen Kairos path")
    if use_qk_l2norm_in_kernel:
        q = _normalized_operand(q)
        k = _normalized_operand(k)
    scale = k.shape[-1] ** -0.5 if scale is None else scale
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    g, beta = g.transpose(1, 2), beta.transpose(1, 2)
    state = initial_state
    if state is None:
        state = torch.zeros(
            (*k.shape[:2], k.shape[-1], v.shape[-1]),
            device=v.device,
            dtype=torch.float32,
        )
    outputs = []
    for start in range(0, q.shape[-2], chunk_size):
        stop = min(start + chunk_size, q.shape[-2])
        qb = q[..., start:stop, :].float() * scale
        kb = k[..., start:stop, :].float()
        vb = v[..., start:stop, :].float()
        log_decay = g[..., start:stop].float().cumsum(dim=-1)
        bb = beta[..., start:stop].float().unsqueeze(-1)
        decay = log_decay.exp().unsqueeze(-1)
        decay_pair = (
            (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).tril().exp().tril()
        )
        gram = kb @ kb.transpose(-1, -2)
        left = (bb * decay_pair * gram).tril(diagonal=-1)
        rhs = bb * (vb - decay * (kb @ state))
        # Unit triangular solve implements the in-block causal recurrence.
        delta = torch.linalg.solve_triangular(
            left, rhs, upper=False, unitriangular=True
        )
        weighted_qk = decay_pair * (qb @ kb.transpose(-1, -2))
        outputs.append((decay * (qb @ state) + weighted_qk @ delta).to(v.dtype))
        terminal = decay_pair[..., -1, :].unsqueeze(-1)
        state = decay[..., -1:, :] * state + kb.transpose(-1, -2) @ (terminal * delta)
    return torch.cat(outputs, dim=-2).transpose(
        1, 2
    ).contiguous(), state if output_final_state else None


def rope_real(x, freqs, num_heads):
    """Same complex rotation with real FP64 multiply and BF16 output."""
    batch, tokens, channels = x.shape
    out = []
    for start in range(0, tokens, 512):
        stop = min(start + 512, tokens)
        operand = (
            x[:, start:stop].reshape(batch, stop - start, num_heads, -1, 2).double()
        )
        coefficients = torch.view_as_real(freqs[start:stop])
        c, s = coefficients.unbind(-1)
        a, b = operand.unbind(-1)
        block = torch.stack((a * c - b * s, a * s + b * c), dim=-1)
        out.append(block.reshape(batch, stop - start, channels).to(x.dtype))
    return torch.cat(out, dim=1)
