"""Generate text-conditioned video with Mochi 1 Preview."""

import json
from pathlib import Path

import torch
from diffusers import MochiPipeline
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests


def generate(config_path, *, device="cuda", resolve_checkpoint=None):
    requests = read_requests(__doc__)
    config = json.loads(config_path.read_text())
    checkpoint = (
        resolve_checkpoint(config)
        if resolve_checkpoint
        else snapshot_download(**config["checkpoint"])
    )
    pipe = MochiPipeline.from_pretrained(checkpoint)
    pipe.enable_sequential_cpu_offload(device=device)
    pipe.enable_vae_tiling()
    for request in requests:
        generator = torch.Generator(device=config["generator_device"]).manual_seed(
            request["seed"]
        )
        with (
            torch.inference_mode(),
            torch.autocast(
                torch.device(device).type, torch.bfloat16, cache_enabled=False
            ),
        ):
            frames = pipe(
                prompt=request["prompt"], generator=generator, **config["sampling"]
            ).frames[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        export_to_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
