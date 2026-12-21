"""Interpolate video between two endpoint images with Morphic's Wan2.2 adapter."""

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image


def main(*, backend=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--start")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--end")
    parser.add_argument("--output")
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.end is None or args.output is None:
            parser.error("--start requires --end and --output")
        requests = [vars(args)]

    if backend is None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[int(os.environ["LOCAL_RANK"])]

    import torch
    import torch.distributed as dist
    from wan.configs import MAX_AREA_CONFIGS, WAN_CONFIGS
    from wan.distributed.util import init_distributed_group
    from wan.image2video import WanI2V
    from wan.utils.utils import save_video

    if backend is None:
        backend = torch.cuda
    backend.set_device(0)
    init_distributed_group()
    rank = dist.get_rank()
    settings = WAN_CONFIGS["i2v-A14B"]
    pipe = WanI2V(
        config=settings,
        checkpoint_dir=snapshot_download(**config["base"]),
        device_id=0,
        rank=rank,
        t5_fsdp=True,
        dit_fsdp=True,
        use_sp=True,
        t5_cpu=False,
        convert_model_dtype=True,
        high_noise_lora_weights_path=hf_hub_download(**config["adapter"]),
    )
    for request in requests:
        with Image.open(request["start"]) as image:
            start = image.convert("RGB")
        with Image.open(request["end"]) as image:
            end = image.convert("RGB")
        with torch.inference_mode():
            video = pipe.generate(
                input_prompt=request.get("prompt") or config["prompt"],
                img=start,
                img_end=end,
                max_area=MAX_AREA_CONFIGS["832*480"],
                frame_num=config["frames"],
                shift=settings.sample_shift,
                sample_solver="unipc",
                sampling_steps=config["steps"],
                guide_scale=settings.sample_guide_scale,
                n_prompt=settings.sample_neg_prompt,
                seed=request["seed"],
                offload_model=False,
            )
        if rank == 0:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_video(
                tensor=video[None],
                save_file=str(output),
                fps=settings.sample_fps,
                nrow=1,
                normalize=True,
                value_range=(-1, 1),
            )
        del video
        backend.empty_cache()
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
