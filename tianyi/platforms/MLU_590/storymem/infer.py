"""Generate one StoryMem shot per reference image on three MLU590 cards."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from wan.utils.utils import save_video

from tianyi.models.storymem import infer as storymem
from tianyi.models.video_diffusion import parse_video_requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    _, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads(Path(storymem.__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    adapters = Path(snapshot_download(**config["adapter"])) / "Wan2.2-MI2V-A14B"
    device = int(os.environ["LOCAL_RANK"])
    torch.mlu.set_device(device)
    dist.init_process_group("cncl")
    rank = dist.get_rank()
    model, pipeline = storymem.load_pipeline(config, checkpoint, adapters, device, rank)
    for request in requests:
        video = pipeline.generate(
            request["prompt"],
            [str(request["image"])],
            shift=model.sample_shift,
            seed=request["seed"],
            **config["sampling"],
        )
        if rank == 0:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_video(video[None], save_file=str(output), fps=model.sample_fps, nrow=1)
            del video
            torch.mlu.empty_cache()
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
