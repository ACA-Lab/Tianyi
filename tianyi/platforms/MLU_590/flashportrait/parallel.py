"""Ulysses sequence parallelism for the two FlashPortrait workers."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.functional import scaled_dot_product_attention


def get_world_group():
    rank = dist.get_rank()
    return SimpleNamespace(rank=rank, local_rank=rank)


def get_sequence_parallel_world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def get_sequence_parallel_rank():
    return dist.get_rank()


def init_distributed_environment(rank, world_size):
    if (rank, world_size) != (dist.get_rank(), dist.get_world_size()):
        raise ValueError("FlashPortrait ranks disagree with the CNCL process group")


def initialize_model_parallel(sequence_parallel_degree, ring_degree, ulysses_degree):
    if (sequence_parallel_degree, ring_degree, ulysses_degree) != (2, 1, 2):
        raise ValueError("FlashPortrait requires two Ulysses ranks and one ring")


def model_parallel_is_initialized():
    return dist.is_initialized()


class SequenceGroup:
    def all_gather(self, tensor, dim=1):
        shards = [torch.empty_like(tensor) for _ in range(dist.get_world_size())]
        dist.all_gather(shards, tensor.contiguous())
        return torch.cat(shards, dim=dim)


def get_sp_group():
    return SequenceGroup()


def exchange(shards):
    received = torch.empty_like(shards)
    dist.all_to_all_single(received, shards)
    return received


def gather_sequence(tensor):
    batch, tokens, heads, width = tensor.shape
    ranks = dist.get_world_size()
    if heads % ranks:
        raise ValueError("Each Ulysses rank needs the same number of attention heads")
    shards = (
        tensor.transpose(0, 1)
        .contiguous()
        .view(tokens, batch, ranks, heads // ranks, width)
    )
    received = exchange(shards.permute(2, 0, 1, 3, 4).contiguous())
    return received.flatten(0, 1).transpose(0, 1).contiguous()


class xFuserLongContextAttention:
    def __call__(self, output, *, query, key, value, window_size):
        if output is not None or window_size != (-1, -1):
            raise ValueError("FlashPortrait uses full self-attention")
        batch, tokens, heads, width = query.shape
        ranks = dist.get_world_size()
        q, k, v = (gather_sequence(x).transpose(1, 2) for x in (query, key, value))
        attended = scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous()
        shards = attended.transpose(0, 1).reshape(
            ranks, tokens, batch, heads // ranks, width
        )
        # Join the rank and head axes while keeping batches separate.
        received = exchange(shards.contiguous())
        return (
            received.permute(2, 1, 0, 3, 4)
            .reshape(batch, tokens, heads, width)
            .contiguous()
        )
