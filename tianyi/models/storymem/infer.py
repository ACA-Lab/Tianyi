"""Generate single-shot videos from a StoryMem reference image."""

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from wan import WanM2V
from wan.configs import WAN_CONFIGS
from wan.utils.utils import save_video

from tianyi.models.video_diffusion import parse_video_requests


def load_pipeline(config, checkpoint, adapters, device, rank):
    model = deepcopy(WAN_CONFIGS["m2v-A14B"])
    for noise in ("low", "high"):
        lora = model[f"{noise}_noise_lora"]
        lora.weight = str(adapters / f"backbone_{noise}_noise.safetensors")
        lora.r = lora.lora_alpha = config["lora_rank"]
    return model, WanM2V(
        config=model,
        checkpoint_dir=checkpoint,
        device_id=device,
        rank=rank,
        t5_fsdp=True,
        dit_fsdp=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    _, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    adapters = Path(snapshot_download(**config["adapter"])) / "Wan2.2-MI2V-A14B"
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    model, pipeline = load_pipeline(config, checkpoint, adapters, device, rank)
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
            save_video(
                video[None],
                save_file=str(output),
                fps=model.sample_fps,
                nrow=1,
            )
            del video
            torch.cuda.empty_cache()
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
