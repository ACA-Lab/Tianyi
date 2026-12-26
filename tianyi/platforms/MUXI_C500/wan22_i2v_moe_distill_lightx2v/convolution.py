"""BF16 reductions for the Wan image encoder on C500."""

import torch
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul


def rms(x, gamma):
    # Four groups of lanes sum channels before the final pairwise reduction.
    groups = x.float().square().reshape(-1, 4, *x.shape[1:])
    lanes = groups[:4].clone()
    for group in groups[4:].split(4):
        lanes += group
    for lane in lanes[1:]:
        lanes[0] += lane
    a, b, c, d = lanes[0]
    norm = ((a + c) + (b + d)).sqrt().bfloat16().clamp_min(1e-12)
    scale = gamma.reshape(len(x), *([1] * (x.ndim - 1)))
    return (x / norm) * (len(x) ** 0.5) * scale


def pointwise(x, layer):
    weight = layer.weight.cpu().flatten(1)
    y = matmul(x.flatten(1).T, weight.T).bfloat16() + layer.bias.cpu()
    return y.T.contiguous().view(len(weight), *x.shape[1:])


def project(patches, weight, bias):
    # A100 visits every kernel position for each group of 32 channels.
    channels = weight.size(1)
    taps = weight[0].numel() // channels

    def pack(t):
        return t.reshape(-1, taps, channels // 32, 32).transpose(1, 2).flatten(1)

    matrix = pack(weight.movedim(1, -1)).T.float().contiguous()
    result = torch.empty(
        (len(weight), *patches.shape[:3]), dtype=bias.dtype, device="cpu"
    )
    # Materialize only a few rows of the 3D sliding window at a time.
    for frame, dest in zip(patches, result.unbind(1), strict=True):
        for rows, out in zip(frame.split(4), dest.split(4, 1), strict=True):
            y = matmul(pack(rows), matrix).bfloat16() + bias
            out.copy_(y.T.reshape_as(out))
    return result


def causal(x, layer, history=None):
    weight = layer.weight.cpu()
    if history is None:
        weight = weight[:, :, -1:]
    else:
        x = F.pad(torch.cat((history, x), 1), (0, 0, 0, 0, 2 - history.size(1), 0))
    frames = F.pad(x, (1, 1, 1, 1)).unfold(1, weight.size(2), 1)
    patches = frames.unfold(2, 3, 1).unfold(3, 3, 1).permute(1, 2, 3, 4, 5, 6, 0)
    return project(patches, weight, layer.bias.cpu())


def spatial(x, layer):
    patches = x.unfold(2, 3, 2).unfold(3, 3, 2).permute(0, 2, 3, 4, 5, 1)
    return project(patches, layer.weight.cpu(), layer.bias.cpu())


def temporal(x, layer):
    patches = x.unfold(1, 3, 2).permute(1, 2, 3, 4, 0)
    return project(patches, layer.weight.cpu(), layer.bias.cpu())


def stem(layer, args, output):
    # Only the first of the 81 input frames contains the reference image.
    first = args[1] is None
    rgb = args[0 if first else 1][0, :, 0].cpu()
    patches = F.pad(rgb, (1, 1, 1, 1)).unfold(1, 3, 1).unfold(2, 3, 1)
    pixels = F.pad(patches.permute(1, 2, 3, 4, 0), (0, 5)).reshape(-1, 72)
    bias = layer.bias.cpu()
    result = bias.view(1, -1, 1, 1, 1).expand(output.shape).clone()
    for frame, tap in enumerate((2,) if first else (1, 0)):
        kernel = layer.weight[:, :, tap].cpu().permute(0, 2, 3, 1)
        weight = F.pad(kernel, (0, 5)).flatten(1)
        result[0, :, frame].flatten(1).copy_(
            (matmul(pixels, weight.T).bfloat16() + bias).T
        )
    return result
