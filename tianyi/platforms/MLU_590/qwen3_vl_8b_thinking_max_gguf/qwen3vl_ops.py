"""Run Qwen3-VL Q8_0 graph operations on MLU590."""

import struct
from functools import lru_cache

import torch
import torch.nn.functional as F
import torch_mlu  # noqa: F401
import torch_mlu_ops

DEVICE = torch.device("mlu:0")
# The CLI loads one immutable pair of GGUFs per process. Cache only owned,
# packed int8 codes and scale copies. Never retain borrowed graph tensors.
packed = {}


def require(ok, what):
    if not ok:
        raise RuntimeError(what)


def start():
    require(torch.mlu.device_count() == 1, "need exactly one MLU")
    torch.mlu.set_device(0)
    torch._C._set_cnmatmul_allow_tf32(False)
    require(not torch._C._get_cnmatmul_allow_tf32(), "cnmatmul tf32")
    torch.set_grad_enabled(False)


def unpack(blocks):
    # [N,K/32,34], first two bytes are one little-endian IEEE half.
    d = blocks[..., :2].contiguous().view(torch.float16)
    return blocks[..., 2:], d.float()


def matmul_q8(a, b, out):
    n, g, width = a.shape
    m = b.size(-2)
    require(
        width == 34
        and b.shape == (1, 1, m, 32 * g)
        and b.dtype == torch.float32
        and out.shape == (1, 1, m, n)
        and out.dtype == torch.float32,
        "Q8 shape/dtype",
    )
    key = (a.data_ptr(), n, g)
    if key not in packed:
        w, d = unpack(a)
        packed[key] = (w.permute(1, 2, 0).contiguous(), d.permute(1, 2, 0).contiguous())
    rhs, dw = packed[key]
    # MMVQ uses Q8_1 half d. MMQ uses FP32 D4 (one d per 32 lanes).
    x = b.reshape(m, g, 32).transpose(0, 1).contiguous()
    peak = x.abs().amax(-1, keepdim=True)
    safe = torch.where(peak == 0, 1.0, peak)
    if m <= 8:
        z, dx = x / (safe / 127.0), (peak / 127.0).half().float()
    else:
        inv = 127.0 / safe
        z, dx = x * inv, torch.where(peak == 0, 0.0, inv.reciprocal())
    mag = z.abs()
    low = mag.floor()
    lhs = (z.sign() * (low + (mag - low >= 0.5).float())).to(torch.int8).contiguous()
    # Bound [group,token,row] FP32 scratch, including the vocabulary head.
    tile = max(8, min(n, (32 * 1024 * 1024 // (g * m)) // 8 * 8))
    for begin in range(0, n, tile):
        sl = slice(begin, begin + tile)
        dot = torch_mlu_ops.batch_matmul(
            lhs, rhs[:, :, sl].contiguous(), dtype=torch.float32, trans_b=False
        )
        require(
            dot.device == DEVICE
            and dot.dtype == torch.float32
            and dot.shape == (g, m, min(tile, n - begin)),
            "int8 BMM",
        )
        dot.mul_(dw[:, :, sl]).mul_(dx)
        out[0, 0, :, sl].copy_(dot.sum(0))


@lru_cache(maxsize=8)
def frequencies(mode, dim, sections, base):
    axes, freq = [], []
    for i in range(dim if mode == 24 else dim // 2):
        if mode == 24:
            axis = int(i >= sections[0])
            exponent = i - axis * sections[0]
        else:
            j = i % sum(sections)
            axis = j % 3 if j < 3 * sections[j % 3] else 3
            exponent = i
        axes.append(axis)
        freq.append(base ** (-2.0 * exponent / dim))
    return (
        torch.tensor(axes, dtype=torch.long, device=DEVICE),
        torch.tensor(freq, dtype=torch.float32, device=DEVICE),
    )


def rope(a, pos, p, f):
    dim, mode = p[1:3]
    sections = p[11:15]
    require(
        mode in (24, 40)
        and p[15] == 0
        and f[7] == 0
        and a.size(-1) == (dim * 2 if mode == 24 else dim),
        "unexpected RoPE config",
    )
    axes, freq = frequencies(mode, dim, sections, f[5])
    angles = pos.reshape(4, a.size(1)).float().index_select(0, axes).T * freq * f[6]
    angles = angles[None, :, None, :]
    cos, sin = angles.cos() * f[8], angles.sin() * f[8]
    x, y = a.chunk(2, -1)
    return torch.cat((x * cos - y * sin, x * sin + y * cos), -1)


def attention(q, k, v, mask, out, scale):
    # ggml Q,K,V are [batch,heads,tokens,dim] here. Result swaps heads/tokens.
    require(
        q.dtype == out.dtype == torch.float32
        and k.dtype == v.dtype == torch.float16
        and k.shape == v.shape
        and q.size(1) % k.size(1) == 0,
        "attention layout",
    )
    group = q.size(1) // k.size(1)
    if group > 1:
        k, v = (x.repeat_interleave(group, dim=1) for x in (k, v))
    kt, vf = k.float().transpose(-2, -1), v.float()
    for i in range(0, q.size(2), 256):
        sl = slice(i, min(q.size(2), i + 256))
        scores = (q[:, :, sl].float() @ kt) * scale
        if mask is not None:
            scores.add_(mask[:, :, sl, : k.size(2)].float())
        probs = scores.softmax(-1)
        out[:, sl].copy_((probs @ vf).transpose(1, 2))


def execute(op, out, inputs, raw):
    a, b, c, mask, sinks = inputs
    require(
        out.device == DEVICE and all(t is None or t.device == DEVICE for t in inputs),
        "foreign device",
    )
    p, f = struct.unpack("<16i", raw), struct.unpack("<16f", raw)
    if op == "MUL_MAT":
        if a.dtype == torch.int8:
            return matmul_q8(a, b, out)
        require(
            a.dtype == torch.float16
            and b.dtype == torch.float32
            and a.size(-1) in (768, 4304),
            "unexpected dense projection",
        )
        value = b @ a.float().transpose(-2, -1)

    elif op == "IM2COL":
        require(p[:7] == (16, 16, 0, 0, 1, 1, 1) and b.size(1) == 3, "patch params")
        value = (
            b.unfold(2, 16, 16)
            .unfold(3, 16, 16)
            .permute(0, 2, 3, 1, 4, 5)
            .reshape(out.shape)
        )
    elif op == "UPSCALE":
        require(p[0] == 257, "position interpolation")
        value = F.interpolate(
            a.contiguous(), size=out.shape[-2:], mode="bilinear", align_corners=True
        )
    elif op == "GET_ROWS":
        ids = b.reshape(-1).long()
        if a.dtype == torch.int8:
            codes, d = unpack(a.index_select(0, ids))
            value = (codes.float() * d).reshape(out.shape)

        else:
            value = a.index_select(-2, ids)
    elif op == "SET_ROWS":
        require(
            c.data_ptr() == out.data_ptr()
            and out.is_contiguous()
            and out.dtype == torch.float16
            and b.numel() == a.size(-2),
            "KV write",
        )
        out.view(-1, out.size(-1)).index_copy_(
            0, b.reshape(-1).long(), a.reshape(-1, out.size(-1)).half()
        )
        return
    elif op == "ROPE":
        require(c is None, "RoPE factors")
        value = rope(a, b, p, f)

    elif op == "FLASH_ATTN_EXT":
        require(
            f[1] == f[2] == 0
            and p[3] == 10
            and sinks is None
            and (mask is None or mask.dtype == torch.float16),
            "unsupported attention",
        )
        return attention(a, b, c, mask, out, f[0])
    elif op in ("DUP", "CPY", "CONT"):
        value = a.reshape(out.shape)
    elif op in ("NORM", "RMS_NORM"):
        x = a - a.mean(-1, keepdim=True) if op == "NORM" else a
        value = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + f[0])
    elif op == "ADD":
        value = a + b
    elif op == "MUL":
        value = a * b
    elif op == "SCALE":
        value = a * f[0] + f[1]
    elif op == "CONCAT":
        value = torch.cat((a, b), dim=3 - p[0])
    elif op == "REPEAT":
        value = a.repeat(*(x // y for x, y in zip(out.shape, a.shape)))
    elif op == "PAD":
        require(not p[8] and min(p[:8]) >= 0, "padding")
        value = F.pad(a, p[:8])
    elif op == "SWIGLU":
        require(b is not None and not p[1], "expected split SwiGLU")
        value = F.silu(a) * b
    elif op == "SILU":
        value = F.silu(a)
    elif op in ("GELU", "GELU_ERF"):
        value = F.gelu(a, approximate="tanh" if op == "GELU" else "none")
    else:
        raise RuntimeError(op)
    require(
        value.device == DEVICE and value.shape == out.shape,
        f"{op} produced {value.shape}, expected {out.shape}",
    )
    out.copy_(value)
