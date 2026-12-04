"""Generate video with the LingBot World V2 14B causal-fast checkpoint."""

import argparse
import json
from pathlib import Path

from tianyi.models.lingbot_world import init_workers
from tianyi.models.lingbot_world_v2 import generate_batch
from tianyi.models.video_diffusion import parse_video_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reproduce-vbench",
        action="store_true",
        help="Replay the archived offload setting and model reloads for the first two samples",
    )
    args, requests = parse_video_requests(parser, image_conditioned=True)
    import torch.distributed as dist
    from huggingface_hub import snapshot_download

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**recipe["checkpoint"])
    rank, local_rank = init_workers()
    if args.reproduce_vbench:
        generate_batch(
            requests[:1], checkpoint, recipe, rank, local_rank, offload_model=True
        )
        generate_batch(
            requests[1:2], checkpoint, recipe, rank, local_rank, offload_model=False
        )
        requests = requests[2:]
    if requests:
        generate_batch(
            requests, checkpoint, recipe, rank, local_rank, offload_model=False
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
