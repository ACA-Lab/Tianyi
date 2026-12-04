"""Run the author ATI sampler on four ranks."""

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
from xfuser.core.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
)

MODEL = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("requests", type=Path)
    args = parser.parse_args()
    config = json.loads((MODEL / "config.json").read_text())
    requests = json.loads(args.requests.read_text())

    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    init_distributed_environment(rank=rank, world_size=world_size)
    initialize_model_parallel(
        sequence_parallel_degree=world_size, ulysses_degree=world_size, ring_degree=1
    )

    wan_config = WAN_CONFIGS["ati-14B"]
    sampler = WanATI(
        config=wan_config,
        checkpoint_dir=str(args.checkpoint),
        device_id=device,
        rank=rank,
        t5_fsdp=True,
        dit_fsdp=True,
        use_usp=True,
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
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
