"""Apply SDXL residual convolutions and timestep projections on C500."""

import torch
import torch.nn.functional as F

from .operators import project, tables
from .projections import lanes


def channel_groups(name, k):
    if (
        k == 1
        or name.startswith(("up_blocks.2.", "down_blocks.0."))
        or name == "conv_out"
    ):
        return 1, 32
    if name in ["down_blocks.1.resnets.0.conv1", "down_blocks.2.resnets.0.conv1"]:
        return 1, 64
    if name in ["up_blocks.1.resnets.0.conv1", "up_blocks.1.resnets.1.conv1"]:
        return 4, 32
    if ".upsamplers." in name:
        return (2 if name.startswith("up_blocks.0.") else 1), 32
    return 5, 32


def bind_convolution(m, name):
    w = m.weight
    o, c, _, k = w.shape
    # Reorder channels once, preserving the reduction order of each residual block.
    n, g = channel_groups(name, k)
    ix = (
        torch.arange(c * k * k, device=w.device)
        .reshape(-1, n, g, k * k)
        .permute(1, 0, 3, 2)
        .reshape(n, -1)
    )
    ws = [w.flatten(1).index_select(1, j).contiguous() for j in ix.unbind(0)]

    def apply(x):
        b, _, H, W = x.shape
        a = (
            F.unfold(x.float(), k, padding=k // 2, stride=m.stride)
            .half()
            .transpose(1, 2)
            .reshape(-1, c * k * k)
        )
        z = sum(project(a.index_select(1, j), v) for j, v in zip(ix.unbind(0), ws))
        y = z.half() + m.bias
        return (
            y.reshape(b, -1, o)
            .transpose(1, 2)
            .reshape(b, o, H // m.stride[0], W // m.stride[1])
            .contiguous()
        )

    m.forward = apply


def timeproj(m):
    def apply(x):
        u, v = lanes(x, m.weight)
        return (u + v + m.bias.float()).half()

    m.forward = apply


def install(pipe):
    net = pipe.unet
    for name, layer in net.named_modules():
        if type(layer) is torch.nn.Conv2d and layer.in_channels != 4:
            bind_convolution(layer, name)
    input_projection(net)

    first = net.time_embedding.linear_1

    def initial(x):
        parts = [
            sum(lanes(a, w)).half().float()
            for a, w in zip(x.split(128, 1), first.weight.split(128, 1))
        ]
        return sum(parts).half() + first.bias

    first.forward = initial
    for m in [
        net.time_embedding.linear_2,
        net.add_embedding.linear_1,
        net.add_embedding.linear_2,
    ]:
        timeproj(m)
    for name, m in net.named_modules():
        if name.endswith(".time_emb_proj"):
            timeproj(m)
    op = pipe.text_encoder_2.text_projection

    def pooled_text(x):
        a = x.float().reshape(80, 16)
        b = op.weight.float().reshape(1280, 80, 16)
        out = x.new_zeros((1280, 16), dtype=torch.float32)
        for j in range(80):
            out = torch.addcmul(out, b[:, j], a[j])
        for j in (8, 4, 2, 1):
            out = out[:, :j] + out[:, j:]
        return out.reshape(1, 1280).half()

    op.forward = pooled_text


def input_projection(net):
    op = net.conv_in

    def apply(x):
        w = op.weight.float().reshape(320, 36)
        a = F.unfold(x.float(), 3, padding=1)
        y = x.new_zeros((2, 320, 6144), dtype=torch.float32)
        for j in range(36):
            y = torch.addcmul(y, w[:, j, None], a[:, None, j, :])
        return (y.half() + op.bias[None, :, None]).view(2, 320, 96, 64)

    op.forward = apply

    def setup(m, values):
        v = values.cuda()

        def freq(t):
            a = t.float().reshape(-1, 1) * v
            return torch.cat((a.cos(), a.sin()), 1)

        m.forward = freq

    setup(net.time_proj, tables()["time"])
    setup(net.add_time_proj, tables()["size"])
