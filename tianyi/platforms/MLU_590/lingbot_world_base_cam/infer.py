"""Run LingBot World Base Cam on eight MLU590 cards."""

import os

import torch
import torch.distributed as dist

from tianyi.models.lingbot_world_base_cam.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def init_workers():
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.mlu.set_device(local_rank)
    set_precision()
    dist.init_process_group("cncl")
    return dist.get_rank(), local_rank


if __name__ == "__main__":
    main(start_workers=init_workers)
