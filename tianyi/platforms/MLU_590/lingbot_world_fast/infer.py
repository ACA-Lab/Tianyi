"""Generate video with LingBot World Fast on four MLU590 cards."""

import os

import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401

from tianyi.models.lingbot_world_fast.infer import run


def init_workers():
    from wan.distributed.util import init_distributed_group

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.mlu.set_device(local_rank)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    dist.init_process_group("cncl")
    init_distributed_group()
    return dist.get_rank(), local_rank


if __name__ == "__main__":
    run(init_workers, torch.mlu.empty_cache)
