"""Generate 384p clips with the Pyramid-Flow video pipeline."""

import json
from pathlib import Path

import torch
from diffusers.utils import export_to_video
from einops import rearrange
from huggingface_hub import snapshot_download
from pyramid_dit import PyramidDiTForVideoGeneration

from tianyi.models.video_diffusion import read_requests


def tile_blocks(blocks, batch, channels, time, height, width):
    return rearrange(
        blocks,
        "(b c t h w) (p q) -> b c t (h p) (w q)",
        b=batch,
        c=channels,
        t=time,
        h=height // 2,
        w=width // 2,
        p=2,
        q=2,
    )


class ProjectedPyramidFlow(PyramidDiTForVideoGeneration):
    def sample_block_noise(self, bs, ch, temp, height, width):
        # At gamma=1/3 the covariance has a zero eigenvalue along the block mean.
        count = bs * ch * temp * (height // 2) * (width // 2)
        z = torch.randn(count, 4)
        blocks = (1 + self.scheduler.config.gamma) ** 0.5 * (
            z - z.mean(dim=1, keepdim=True)
        )
        return tile_blocks(blocks, bs, ch, temp, height, width)


def run_cli(config_path, model_class, *, device="cuda", prefix_seed=None):
    requests = read_requests(__doc__)
    config = json.loads(config_path.read_text())
    if config["sequential_offload"] and prefix_seed is not None:
        torch.manual_seed(prefix_seed)
    model = model_class(
        snapshot_download(**config["checkpoint"]),
        model_name=config["model_name"],
        model_dtype="bf16",
        model_variant="diffusion_transformer_384p",
    )
    model.vae.enable_tiling()
    if config["sequential_offload"]:
        model.enable_sequential_cpu_offload()
    else:
        model.vae.to(device)
        model.dit.to(device)
        model.text_encoder.to(device)
        if prefix_seed is not None:
            torch.manual_seed(prefix_seed)

    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        for request in requests:
            torch.manual_seed(request["seed"])
            frames = model.generate(prompt=request["prompt"], **config["sampling"])
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(output), fps=config["fps"])
