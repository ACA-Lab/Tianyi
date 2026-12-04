"""Generate video from an image and prompt with LingBot World Base Cam."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from tianyi.models.video_diffusion import read_requests


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    import torch
    import torch.distributed as dist
    from huggingface_hub import snapshot_download
    from PIL import Image
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.distributed.util import init_distributed_group
    from wan.image2video import WanI2V
    from wan.utils.utils import save_video

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**recipe["checkpoint"])
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    init_distributed_group()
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
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output.parent) as folder:
                rendered = Path(folder) / output.name
                save_video(
                    video[None],
                    str(rendered),
                    fps=config.sample_fps,
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1),
                )
                rendered.replace(output)
        del video
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
