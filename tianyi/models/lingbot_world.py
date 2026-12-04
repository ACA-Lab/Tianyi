"""Distributed runtime and native video output shared by LingBot World models."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory


def init_workers():
    import torch
    import torch.distributed as dist
    from wan.distributed.util import init_distributed_group

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    init_distributed_group()
    return rank, local_rank


def save_clip(video, output, fps):
    from wan.utils.utils import save_video

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        rendered = Path(folder) / output.name
        save_video(
            video[None],
            str(rendered),
            fps=fps,
            nrow=1,
            normalize=True,
            value_range=(-1, 1),
        )
        if not rendered.is_file() or not rendered.stat().st_size:
            raise RuntimeError(f"LingBot failed to encode {output}")
        rendered.replace(output)
