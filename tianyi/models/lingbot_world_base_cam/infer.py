"""Generate video from an image and prompt with LingBot World Base Cam."""

import json
from pathlib import Path

from tianyi.models.lingbot_world import init_workers, save_clip
from tianyi.models.video_diffusion import read_requests


def main(start_workers=init_workers):
    requests = read_requests(__doc__, image_conditioned=True)
    import torch.distributed as dist
    from huggingface_hub import snapshot_download
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.image2video import WanI2V

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**recipe["checkpoint"])
    rank, local_rank = start_workers()
    config = WAN_CONFIGS["i2v-A14B"]
    pipeline = WanI2V(
        config=config,
        checkpoint_dir=checkpoint,
        device_id=local_rank,
        rank=rank,
        t5_fsdp=True,
        dit_fsdp=True,
        use_sp=True,
    )
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        video = pipeline.generate(
            request["prompt"],
            image,
            max_area=MAX_AREA_CONFIGS[recipe["size"]],
            frame_num=recipe["frames"],
            shift=config.sample_shift,
            sample_solver="unipc",
            sampling_steps=config.sample_steps,
            guide_scale=config.sample_guide_scale,
            seed=request["seed"],
            offload_model=False,
        )
        if rank == 0:
            save_clip(video, request["output"], config.sample_fps)
        del video
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
