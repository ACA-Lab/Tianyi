"""Match the FP16 CLIP vision encoder used to condition SteadyDancer."""

import ctypes
import math
from functools import lru_cache

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.kohaku_xl_epsilon import tables
from tianyi.platforms.MLU_590.wan13b_causvid_musubi.ops import project, table


@lru_cache(maxsize=1)
def kernels():
    lib = ctypes.CDLL("/opt/tianyi/steadydancer/vision.so")
    ptr = ctypes.c_void_p
    lib.update_sum.argtypes = [ctypes.c_int, ptr, ptr, ptr]
    lib.norm1280.argtypes = [ptr] * 5
    lib.resize_frame.argtypes = lib.resize_clip.argtypes = [ptr, ptr]
    for op in (lib.update_sum, lib.norm1280, lib.resize_frame, lib.resize_clip):
        op.restype = None
    return lib


def resize(x, size):
    if (
        tuple(x.shape) != (1, 3, 480, 832)
        or x.dtype != torch.float32
        or size not in ((464, 832), (224, 224))
    ):
        return F.interpolate(x, size=size, mode="bicubic", align_corners=False)
    op = kernels().resize_clip if size == (224, 224) else kernels().resize_frame
    src = x.detach().cpu().contiguous()[0]
    dst = src.new_empty(1, 3, *size)
    for channel, output in zip(src, dst[0], strict=True):
        op(channel.data_ptr(), output.data_ptr())
    return dst.to(x.device)


@lru_cache(maxsize=1)
def gelu_table():
    return tables.load(tables.GELU, torch.float16, "cpu")


def layer_norm(x, w, b):
    x = x.contiguous()
    w, b = w.float().contiguous(), b.float().contiguous()
    if (
        x.shape != (1, 257, 1280)
        or x.dtype != torch.float16
        or w.shape != b.shape
        or w.shape != (1280,)
    ):
        raise ValueError("Expected 257 ViT-H tokens with 1280 channels")
    y = torch.empty_like(x)
    kernels().norm1280(
        x.data_ptr(),
        w.data_ptr(),
        b.data_ptr(),
        y.data_ptr(),
        table("rsqrt").data_ptr(),
    )
    return y


def patch_embedding(x, w):
    p = (
        x.half()
        .reshape(3, 16, 14, 16, 14)
        .permute(1, 3, 0, 2, 4)
        .reshape(256, 588)
        .float()
    )
    w = w.flatten(1).float()
    z = p.new_zeros(256, 1280)
    for i in range(588):
        z.addcmul_(p[:, i, None], w[None, :, i])
    return z.half().reshape(16, 16, 1280).permute(2, 0, 1).unsqueeze(0)


def linear(x, w, b):
    if w.shape == (1280, 1280):
        # Two K partitions, alternating 32-channel panels. Bias joins partition 0 first.
        a = x[0].reshape(257, 20, 2, 32)
        u = w.reshape(1280, 20, 2, 32)

        def part(i):
            return project(
                a[:, :, i].reshape(257, 640), u[:, :, i].reshape(1280, 640).T
            )

        return (b.float() + part(0) + part(1)).half()[None]
    if x.size(-1) == 5120:
        z = project(x[0, :, :2560], w[:, :2560].T).half().float()
        y = project(x[0, :, 2560:], w[:, 2560:].T)
        # Split K stores the first partial in FP16. Bias belongs to the final partial.
        return (y + b.float() + z).half()[None]
    return (project(x[0], w.T) + b.float()).half()[None]


def exp2(x):
    t = (-x.clamp_min(-126) * 16777216).floor().long()
    return torch.where(
        x < -126, 0.0, torch.ldexp(table("exp2")[t & 0xFFFFFF], -(t >> 24).int())
    )


def attention(x):
    # FA2 varlen, 16 heads of dimension 80. Reverse key blocks, four partial sums.
    step = 64
    q, k, v = x.reshape(257, 3, 16, 80).permute(1, 2, 0, 3).float()
    acc = q.new_zeros(q.shape)
    den = q.new_zeros(16, 257, 4)
    mx = q.new_full((16, 257, 1), float("-inf"))
    scale = q.new_tensor(80**-0.5) * math.log2(math.e)
    for i in range(256, -1, -step):
        n = min(step, 257 - i)
        s = torch.stack(
            [
                project(q[h], F.pad(k[h, i : i + n], (0, 0, 0, step - n)).T)
                for h in range(16)
            ]
        )
        s[:, :, n:] = -torch.inf
        new = torch.maximum(mx, s.amax(-1, keepdim=True))
        alpha = exp2((mx - new) * scale)
        acc.mul_(alpha)
        arg = s * scale - new * scale
        p = exp2(arg)
        # Round the rescale and first term together, then accumulate in lane order.
        p = p.contiguous()
        alpha = alpha.contiguous()
        kernels().update_sum(16 * 257, den.data_ptr(), alpha.data_ptr(), p.data_ptr())
        ph = p.half().float()
        for h in range(16):
            project(ph[h], F.pad(v[h, i : i + n], (0, 0, 0, step - n)), acc[h])
        mx = new
    den = (den[..., :2] + den[..., 2:]).sum(-1, keepdim=True)
    return (acc * den.reciprocal()).half().transpose(0, 1).reshape(1, 257, 1280)


def encode(x, sd):
    device = x.device
    x = x.detach().cpu()
    if (
        x.shape != (1, 3, 224, 224)
        or x.dtype != torch.float32
        or not torch.isfinite(x).all()
    ):
        raise ValueError("Expected one finite normalized FP32 image")

    def weight(k):
        w = sd[k]
        if w.dtype != torch.float16:
            raise TypeError(k)
        return w.detach().cpu()

    def op(k, x, f):
        y = f(x, weight(k + ".weight"), weight(k + ".bias"))
        return y

    w = weight("patch_embedding.weight")
    z = patch_embedding(x, w)
    z = torch.cat([weight("cls_embedding"), z.flatten(2).transpose(1, 2)], 1) + weight(
        "pos_embedding"
    )
    z = op("pre_norm", z, layer_norm)
    for i in range(31):
        k = f"transformer.{i}"
        a = op(k + ".norm1", z, layer_norm)
        a = op(k + ".attn.to_qkv", a, linear)
        a = attention(a)
        z = z + op(k + ".attn.proj", a, linear)
        a = op(k + ".norm2", z, layer_norm)
        a = op(k + ".mlp.0", a, linear)
        a = gelu_table()[a.contiguous().view(torch.int16).long() & 65535]
        z = z + op(k + ".mlp.2", a, linear)
    return z.to(device)
