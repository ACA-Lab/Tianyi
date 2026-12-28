"""Generate videos with the Open-Sora-Plan v1.3 text-to-video pipeline."""

import json
from argparse import Namespace
from pathlib import Path

import imageio.v2 as imageio
import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from opensora.utils.sample_utils import init_gpu_env, prepare_pipeline
from opensora.utils.utils import set_seed

from tianyi.models.video_diffusion import read_requests

CONFIG = Path(__file__).with_name("config.json")


def pipeline_args(config):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    encoder = snapshot_download(**config["text_encoder"])
    return Namespace(
        model_path=str(checkpoint / "any93x640x640"),
        ae="WFVAEModel_D8_4x8x8",
        ae_path=str(checkpoint / "vae"),
        text_encoder_name_1=encoder,
        text_encoder_name_2=None,
        cache_dir=None,
        version="v1_3",
        model_type="t2v",
        enable_tiling=False,
        save_memory=False,
        compile=False,
        sp=False,
        **config["scheduler"],
    )


def generate_video(pipeline, config, row):
    video = pipeline(row["prompt"], **config["sampling"]).videos[0]
    output = Path(row["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(output), video, fps=config["fps"], quality=6)


def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    args = init_gpu_env(pipeline_args(config))
    try:
        pipeline = prepare_pipeline(args, torch.float16, torch.cuda.current_device())
        for row in requests:
            set_seed(row["seed"], rank=args.local_rank, device_specific=True)
            generate_video(pipeline, config, row)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
