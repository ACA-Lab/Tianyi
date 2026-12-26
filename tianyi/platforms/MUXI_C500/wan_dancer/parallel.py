"""Two-way Ulysses attention for Wan-Dancer on C500."""

import torch
import torch.distributed as dist
from flash_attn import flash_attn_func

get_sequence_parallel_rank = dist.get_rank
get_sequence_parallel_world_size = dist.get_world_size


class SequenceGroup:
    ranks = (0, 1)

    def all_gather(self, value, dim=1):
        value = value.contiguous()
        parts = [torch.empty_like(value) for _ in self.ranks]
        dist.all_gather(parts, value)
        return torch.cat(parts, dim=dim)

    def broadcast(self, value, src=0):
        value = value.contiguous()
        dist.broadcast(value, src=src)
        return value


def get_sp_group():
    return SequenceGroup()


def exchange(x, scatter, gather):
    send = torch.stack(x.chunk(2, dim=scatter)).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return torch.cat(recv.unbind(), dim=gather)


class LongContextAttention(torch.nn.Module):
    def forward(self, query, key, value):
        # Each rank needs the full sequence for its half of the heads.
        q, k, v = (exchange(x, 2, 1) for x in (query, key, value))
        return exchange(flash_attn_func(q, k, v), 1, 2)
