"""Generate video with the LingBot World V2 14B causal-fast checkpoint."""

import argparse
import gc
import json
from pathlib import Path

from tianyi.models.lingbot_world import init_workers, save_clip
from tianyi.models.video_diffusion import parse_video_requests

ACTION_PATH = "/opt/tianyi/lingbot-world-v2/examples/03"


def generate_batch(requests, checkpoint, recipe, rank, local_rank, offload_model):
    import torch
    import torch.distributed as dist
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.image2video import WanI2VCausal

    config = WAN_CONFIGS["i2v-A14B"]
    pipeline = WanI2VCausal(
        config=config,
        checkpoint_dir=checkpoint,
        device_id=local_rank,
        rank=rank,
        dit_fsdp=True,
        t5_fsdp=True,
        use_sp=True,
        local_attn_size=recipe["local_attn_size"],
        sink_size=recipe["sink_size"],
        infer_mode="causal_fast",
    )
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        video = pipeline.generate(
            request["prompt"],
            image,
            action_path=ACTION_PATH,
            max_area=MAX_AREA_CONFIGS[recipe["size"]],
            frame_num=recipe["frames"],
            chunk_size=recipe["chunk_size"],
            shift=config.sample_shift,
            seed=request["seed"],
            offload_model=offload_model,
        )
        if rank == 0:
            save_clip(video, request["output"], config.sample_fps)
        del video
        dist.barrier()
    del pipeline
    gc.collect()
    torch.cuda.empty_cache()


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
