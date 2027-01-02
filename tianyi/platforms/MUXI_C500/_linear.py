"""Linear projections with fixed row and column blocks on MetaX C500."""

import torch
from torch.nn import functional as F


def linear_blocks(x, weight, bias, *, rows, columns, tile_rows=False):
    out_features, in_features = weight.shape
    if tile_rows and (x.dtype != torch.float16 or not x.is_contiguous()):
        return F.linear(x, weight, bias)
    values = x.reshape(-1, in_features)
    count = len(values)
    if count > rows and not tile_rows:
        return F.linear(x, weight, bias)

    # Pad only independent rows and outputs so each FP16 dot product stays intact.
    if count < rows:
        values = F.pad(values, (0, 0, 0, rows - count))
    padding = -out_features % columns
    if padding:
        weight = F.pad(weight, (0, 0, 0, padding))
        if bias is not None:
            bias = F.pad(bias, (0, padding))

    def linear(block):
        parts = []
        for i, w in enumerate(weight.split(columns)):
            b = bias[i * columns : (i + 1) * columns] if bias is not None else None
            parts.append(F.linear(block, w, b))
        return torch.cat(parts, dim=1)

    if tile_rows:
        output = torch.cat([linear(block) for block in values.split(rows)])
    else:
        output = linear(values)
    output = output[:count, :out_features].contiguous()
    return output.view(*x.shape[:-1], out_features)


def token_projection(values, weight, *, columns):
    # Each group of 128 tokens sees every input channel.
    groups = values.contiguous().view(-1, 128, weight.size(1))
    parts = []
    for block in weight.split(columns):
        parts.append(torch.bmm(groups, block.t().expand(len(groups), -1, -1)))
    return torch.cat(parts, dim=-1).view(-1, weight.size(0))


def project_rank(layer, x):
    # Pad only the output units of the low-rank projection.
    weight = F.pad(layer.weight, (0, 0, 0, 128 - layer.out_features))
    return F.linear(x, weight)[..., : layer.out_features].contiguous()
