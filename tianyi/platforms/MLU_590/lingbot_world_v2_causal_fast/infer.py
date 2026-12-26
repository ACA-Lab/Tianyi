"""Generate LingBot World V2 clips on five MLU590 cards."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from wan.distributed.util import init_distributed_group

from tianyi.models.lingbot_world_v2 import generate_batch
from tianyi.models.video_diffusion import parse_video_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reproduce-vbench",
        action="store_true",
        help="Replay the VBench batch boundaries and first-sample offload",
    )
    args, requests = parse_video_requests(parser, image_conditioned=True)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/lingbot_world_v2_causal_fast/config.json"
    )
    recipe = json.loads(config.read_text())
    checkpoint = snapshot_download(**recipe["checkpoint"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.mlu.set_device(local_rank)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    dist.init_process_group("cncl")
    try:
        init_distributed_group()
        # The first two samples ran separately. Later MLU runs held four clips per load.
        start = 0
        while start < len(requests):
            stop = len(requests)
            if args.reproduce_vbench:
                stop = start + (1 if start < 2 else 4)
            generate_batch(
                requests[start:stop],
                checkpoint,
                recipe,
                dist.get_rank(),
                local_rank,
                offload_model=args.reproduce_vbench and start == 0,
            )
            torch.mlu.empty_cache()
            start = stop
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
