"""Run the author ATI sampler on the allocated GPUs."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image
from wan import WanATI
from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
from wan.utils.motion import get_tracks_inference
from wan.utils.utils import cache_video

MODEL = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()
    config = json.loads((MODEL / "config.json").read_text())
    requests = json.loads(args.requests.read_text())

    device = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    torch.cuda.set_device(device)
    if distributed:
        from xfuser.core.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )

        dist.init_process_group("nccl")
        init_distributed_environment(rank=rank, world_size=world_size)
        initialize_model_parallel(
            sequence_parallel_degree=world_size,
            ulysses_degree=world_size,
            ring_degree=1,
        )
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True

    wan_config = WAN_CONFIGS["ati-14B"]
    sampler = WanATI(
        config=wan_config,
        checkpoint_dir=str(args.checkpoint),
        device_id=device,
        rank=rank,
        t5_fsdp=distributed,
        dit_fsdp=distributed,
        use_usp=distributed,
    )
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        tracks = get_tracks_inference(request["track"], image.height, image.width)
        video = sampler.generate(
            request["prompt"].strip(),
            image,
            tracks,
            max_area=MAX_AREA_CONFIGS[config["size"]],
            seed=request["seed"],
            **config["sampling"],
        )
        if rank == 0:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            written = cache_video(
                tensor=video[None],
                save_file=str(output),
                fps=wan_config.sample_fps,
                nrow=1,
                normalize=True,
                value_range=(-1, 1),
            )
            if written is None:
                raise RuntimeError(f"ATI failed to write {output}")
        if distributed:
            dist.barrier()
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
