"""Generate a video with LingBot World V2 Causal Fast on one MetaX C500."""

import argparse
import json
from pathlib import Path

from tianyi.models.lingbot_world import init_workers, save_clip
from tianyi.models.lingbot_world_v2 import ACTION_PATH
from tianyi.models.video_diffusion import parse_video_requests

MODEL_DIR = Path(__file__).resolve().parents[3] / "models/lingbot_world_v2_causal_fast"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reproduce-vbench",
        action="store_true",
        help="Enable model offload for the first VBench clip only",
    )
    args, requests = parse_video_requests(parser, image_conditioned=True)

    import torch.distributed as dist
    from huggingface_hub import snapshot_download
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.image2video import WanI2VCausal

    recipe = json.loads((MODEL_DIR / "config.json").read_text())
    checkpoint = snapshot_download(**recipe["checkpoint"])
    rank, local_rank = init_workers()
    config = WAN_CONFIGS["i2v-A14B"]
    pipeline = WanI2VCausal(
        config=config,
        checkpoint_dir=checkpoint,
        device_id=local_rank,
        rank=rank,
        local_attn_size=recipe["local_attn_size"],
        sink_size=recipe["sink_size"],
        infer_mode="causal_fast",
    )
    for index, request in enumerate(requests):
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
            offload_model=args.reproduce_vbench and index == 0,
        )
        save_clip(video, request["output"], config.sample_fps)
        del video
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
