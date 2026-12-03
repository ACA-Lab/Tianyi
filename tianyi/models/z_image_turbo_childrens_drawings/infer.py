"""Generate images with the Children's Drawings adapter on Z-Image-Turbo."""

import json
from pathlib import Path

import torch
from diffusers import ZImagePipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import generate_image
from tianyi.models.video_diffusion import read_requests
from tianyi.models.z_image_lora import load_rank_scaled_lora


def generate_shard(rank, workers, requests, base, adapter, sampling):
    torch.cuda.set_device(rank)
    pipe = ZImagePipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    load_rank_scaled_lora(pipe, adapter, "pixel_art")
    pipe.enable_model_cpu_offload(gpu_id=rank)
    start = rank * len(requests) // workers
    end = (rank + 1) * len(requests) // workers
    for item in requests[start:end]:
        image = generate_image(pipe, item["prompt"], seed=item["seed"], **sampling)
        output = Path(item["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)


def main():
    requests = read_requests(__doc__)
    workers = min(torch.cuda.device_count(), len(requests))
    if not workers:
        raise ValueError("Generation requires a CUDA device and at least one request")
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = snapshot_download(**config["base"])
    adapter = hf_hub_download(**config["adapter"])
    args = (workers, requests, base, adapter, config["sampling"])
    if workers == 1:
        generate_shard(0, *args)
    else:
        torch.multiprocessing.spawn(generate_shard, args=args, nprocs=workers)


if __name__ == "__main__":
    main()
