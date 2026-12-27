"""Decode the packed 4-bit weights used by Nunchaku on Ascend."""

import torch


def unpack_weight(packed, packer):
    # Each MMA word stores eight signed nibbles in lane order.
    rows, half_width = packed.shape
    width = half_width * 2
    words = packed.contiguous().view(torch.int32).long()
    values = (words.unsqueeze(-1) >> torch.arange(0, 32, 4)) & 15
    values = torch.where(values >= 8, values - 16, values).to(torch.int8)
    tiles = values.reshape(
        rows // packer.mem_n,
        width // packer.mem_k,
        packer.num_k_packs,
        packer.num_n_packs,
        packer.num_n_lanes,
        packer.num_k_lanes,
        packer.n_pack_size,
        packer.k_pack_size,
        packer.reg_n,
        packer.reg_k,
    )
    return tiles.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).reshape(rows, width)


def unpack_scale(packed, rows, packer):
    size = min(max(packer.warp_n // packer.num_lanes, 2), 8)
    lanes = min(packer.num_lanes, packer.warp_n // size)
    packs = packer.warp_n // (size * lanes)
    tiles = packed.reshape(
        rows // packer.warp_n, -1, packs, lanes // 4, 4, size // 2, 2
    )
    return tiles.permute(0, 2, 3, 5, 4, 6, 1).reshape(rows, -1)


def unpack_awq_weight(qweight, scales, zeros):
    groups, rows = scales.shape
    width = groups * 64
    words = qweight.long().reshape(rows // 4, width // 64, 4, 2, 4)
    values = (words.unsqueeze(-1) >> torch.arange(0, 32, 4)) & 15
    tiles = values.reshape(rows // 4, width // 64, 4, 2, 4, 2, 4)
    groups = tiles.permute(0, 2, 1, 3, 6, 4, 5).reshape(rows, width // 64, 64)
    weight = torch.addcmul(
        zeros.T.float().unsqueeze(-1),
        groups.float(),
        scales.T.float().unsqueeze(-1),
    )
    return weight.bfloat16().reshape(rows, width)
