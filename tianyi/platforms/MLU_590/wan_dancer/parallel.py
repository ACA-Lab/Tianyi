"""Split the sequence across two MLU590 cards using Ulysses and CNCL."""

import os

import torch
import torch.distributed as dist
from flash_attn import flash_attn_func


def bind_worker():
    rank = int(os.environ["LOCAL_RANK"])
    if (
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_WORLD_SIZE"]),
        int(os.environ["RANK"]),
        torch.mlu.device_count(),
    ) != (2, 2, rank, 2):
        raise RuntimeError("require one node exposing the assigned pair only")
    torch.mlu.set_device(rank)


def init_distributed_environment(rank, world_size):
    if (rank, world_size, dist.get_backend()) != (
        torch.mlu.current_device(),
        2,
        "cncl",
    ):
        raise RuntimeError("invalid CNCL group")


def initialize_model_parallel(
    data_parallel_degree, sequence_parallel_degree, ring_degree, ulysses_degree
):
    if (
        data_parallel_degree,
        sequence_parallel_degree,
        ring_degree,
        ulysses_degree,
    ) != (1, 2, 1, 2):
        raise ValueError("only DP1/SP2/ring1/Ulysses2 supported")


get_sequence_parallel_rank = dist.get_rank
get_sequence_parallel_world_size = dist.get_world_size


class Group:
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
    return Group()


def exchange(x, scatter, gather):
    if x.size(scatter) % 2:
        raise ValueError("non-divisible Ulysses partition")
    send = torch.stack(x.chunk(2, dim=scatter), dim=0).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return torch.cat(recv.unbind(0), dim=gather)


class LongContextAttention(torch.nn.Module):
    def forward(self, query, key, value):
        # Gather the full sequence for half the heads, then restore the local slice.
        q, k, v = (exchange(x, 2, 1) for x in (query, key, value))
        return exchange(flash_attn_func(q, k, v), 1, 2)


def rotate(value, frequencies, heads):
    # Rotate in complex128 on the host. Only one 256-token tile needs FP64 storage.
    host = value.contiguous().to("cpu", copy=True)
    tokens, width = host.shape[1:]
    local = frequencies.narrow(0, dist.get_rank() * tokens, tokens).contiguous()
    block = torch.empty(
        (256, heads, width // heads // 2, 2), dtype=torch.float64, device="cpu"
    )
    for start in range(0, tokens, 256):
        rows = host[0, start : start + 256]
        tile = block[: len(rows)]
        tile.copy_(rows.view_as(tile))
        torch.view_as_complex(tile).mul_(local[start : start + len(rows)])
        rows.copy_(tile.view_as(rows))
    return host.to(value.device)
