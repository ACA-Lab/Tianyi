"""Sparse 3D convolutions and variable-length attention for the PhysX mesh decoder."""

import itertools
import math

import torch
import torch.nn as nn
from torch.nn.functional import scaled_dot_product_attention


class NativeSparseTensorData:
    """Keep sparse features, coordinates and the grid shape together."""

    def __init__(self, features, indices, spatial_shape, batch_size):
        self.features = features
        self.indices = indices
        self.spatial_shape = spatial_shape
        self.batch_size = batch_size

    def replace_feature(self, features):
        return NativeSparseTensorData(
            features, self.indices, self.spatial_shape, self.batch_size
        )

    def dense(self):
        output = self.features.new_zeros(
            (self.batch_size, self.features.shape[1], *self.spatial_shape)
        )
        c = self.indices.long()
        output[c[:, 0], :, c[:, 1], c[:, 2], c[:, 3]] = self.features
        return output


class _SubMConvKernel(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        # The checkpoint uses spconv order [C_out, K_z, K_y, K_x, C_in].
        self.weight = nn.Parameter(
            torch.empty(
                out_channels, kernel_size, kernel_size, kernel_size, in_channels
            )
        )
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))


class SparseConv3d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        dilation=1,
        padding=None,
        bias=True,
        indice_key=None,
    ):
        super().__init__()
        if stride != 1 or dilation != 1 or padding is not None:
            raise NotImplementedError(
                "NPU backend currently supports only submanifold stride-1 convolution"
            )
        if not isinstance(kernel_size, int) or kernel_size not in (1, 3):
            raise NotImplementedError(f"unsupported sparse kernel {kernel_size}")
        self.conv = _SubMConvKernel(in_channels, out_channels, kernel_size, bias)

    def forward(self, x):
        feats = x.feats
        kernel = self.conv.kernel_size
        if kernel == 1:
            result = feats @ self.conv.weight[:, 0, 0, 0, :].T
        else:
            assert x.shape[0] == 1
            idx = x.coords[:, 1:].cpu().long()
            assert idx.shape[1] == 3 and idx.min() >= 0
            extent = tuple((idx.amax(dim=0) + 3).tolist())
            table = torch.full(extent, -1, dtype=torch.long)
            # spconv input order, Kz, Ky, Kx, channels. Padding uses index -1.
            table[tuple((idx + 1).T)] = torch.arange(len(feats))
            shifts = torch.tensor(list(itertools.product(range(3), repeat=3)))
            weights = self.conv.weight.reshape(
                self.conv.out_channels, -1
            ).T.contiguous()
            values = torch.cat([feats, feats.new_zeros((1, feats.shape[1]))])
            outputs = []
            for block in idx.split(2048):
                nbr = table[tuple((block[:, None, :] + shifts).unbind(-1))]
                ids = nbr.masked_fill(nbr < 0, len(feats)).flatten().to(feats.device)
                matrix = values.index_select(0, ids).reshape(len(block), -1)
                outputs.append(matrix @ weights)
            result = torch.cat(outputs)
        if self.conv.bias is not None:
            result = result + self.conv.bias
        return x.replace(result)


def separate_sdpa(q, k, v, q_lens, kv_lens):
    assert q.device == k.device == v.device
    assert len(q_lens) == len(kv_lens)
    outputs = []
    q_start = kv_start = 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        qs = q[q_start : q_start + q_len].transpose(0, 1).unsqueeze(0)
        ks = k[kv_start : kv_start + kv_len].transpose(0, 1).unsqueeze(0)
        vs = v[kv_start : kv_start + kv_len].transpose(0, 1).unsqueeze(0)
        result = scaled_dot_product_attention(qs, ks, vs)
        outputs.append(result.squeeze(0).transpose(0, 1))
        q_start += q_len
        kv_start += kv_len
    assert q_start == len(q) and kv_start == len(k)
    return torch.cat(outputs, dim=0)


def packed_sdpa(qkv, seq_lens):
    q, k, v = qkv.unbind(dim=1)
    return separate_sdpa(q, k, v, seq_lens, seq_lens)
