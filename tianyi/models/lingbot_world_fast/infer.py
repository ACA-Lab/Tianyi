"""Generate image-conditioned video with the LingBot World Fast checkpoint."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.lingbot_world import init_workers, save_clip
from tianyi.models.video_diffusion import read_requests


def checkpoint_layout(root, checkpoint, base, config):
    (root / config.fast_noise_checkpoint).symlink_to(
        checkpoint, target_is_directory=True
    )
    for name in (config.t5_checkpoint, config.vae_checkpoint, config.t5_tokenizer):
        link = root / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(base / name)


def run(start_workers, empty_cache):
    requests = read_requests(__doc__, image_conditioned=True)
    import torch.distributed as dist
    from huggingface_hub import snapshot_download
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.image2video_fast import WanI2VFast

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**recipe["checkpoint"])
    base = Path(snapshot_download(**recipe["base"]))
    rank, local_rank = start_workers()
    config = WAN_CONFIGS["i2v-A14B"]
    # The publisher selects the control adapter from the checkpoint directory name.
    with TemporaryDirectory(prefix="lingbot-world-fast-cam-") as directory:
        checkpoint_layout(Path(directory), checkpoint, base, config)
        for request in requests:
            pipeline = WanI2VFast(
                config=config,
                checkpoint_dir=directory,
                device_id=local_rank,
                rank=rank,
                dit_fsdp=True,
                t5_cpu=True,
                use_sp=True,
            )
            with Image.open(request["image"]) as source:
                image = source.convert("RGB")
            video = pipeline.generate(
                request["prompt"],
                image,
                action_path=None,
                chunk_size=recipe["chunk_size"],
                max_area=MAX_AREA_CONFIGS[recipe["size"]],
                frame_num=recipe["frames"],
                shift=config.sample_shift,
                seed=request["seed"],
                offload_model=True,
            )
            if rank == 0:
                save_clip(video, request["output"], config.sample_fps)
            del pipeline, video
            gc.collect()
            empty_cache()
            dist.barrier()
    dist.destroy_process_group()


def main():
    import torch

    run(init_workers, torch.cuda.empty_cache)


if __name__ == "__main__":
    main()
