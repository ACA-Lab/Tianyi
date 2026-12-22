"""Record the A100 rounding offsets used by PhotoMaker V2's identity encoder."""

import math

import numpy as np
import torch
import triton
import triton.language as tl

from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.capture import (
    attention,
    delta,
    interval,
)


@triton.jit
def attention_log(values, result):
    indices = tl.program_id(0) * 256 + tl.arange(0, 256)
    x = tl.load(values + indices)
    y = tl.inline_asm_elementwise(
        "lg2.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    tl.store(result + indices, y)


def capture():
    logs = []
    for exponent in range(8):
        x = interval(exponent)
        y = torch.empty_like(x)
        attention_log[(x.numel() // 256,)](x, y)
        logs.append(delta(y * math.log(2), x.double().log()).cpu().numpy())

    exps = []
    powers = []
    for exponent in range(-26, 7):
        x = interval(exponent)
        exps.append(delta((-x).exp(), (-x.double()).exp()).char().cpu().numpy())
        powers.append(attention(x, "ex2", exponent).char().cpu().numpy())

    x = interval(0, 2)
    cpu = x.cpu()
    half = torch.arange(65536, device="cuda").short().view(torch.float16)
    finite = half.masked_fill(~half.isfinite(), 0)

    def basis(size):
        return (
            (
                -math.log(10000)
                * torch.arange(size, dtype=torch.float32, device="cuda")
                / size
            )
            .exp()
            .cpu()
            .numpy()
        )

    np.savez_compressed(
        "/outputs/photomaker.npz",
        exp=np.concatenate(exps),
        log=delta(interval(0).log(), interval(0).double().log()).char().cpu().numpy(),
        attention_log=np.concatenate(logs),
        ex2=np.concatenate(powers),
        rsqrt=delta(x.rsqrt(), x.double().rsqrt()).char().cpu().numpy(),
        sqrt=delta(cpu.sqrt(), cpu.double().sqrt()).char().numpy(),
        time=basis(160),
        size=basis(128),
        silu32=torch.nn.functional.silu(half.float()).half().cpu().numpy(),
        quick=(finite * torch.sigmoid(1.702 * finite)).cpu().numpy(),
        gelu16=torch.nn.functional.gelu(finite).cpu().numpy(),
    )


if __name__ == "__main__":
    capture()
