"""Generate 16-frame videos with OpenVid STDiT on MetaX C500."""

import json
import subprocess
from pathlib import Path

import torch
from mmengine.runner import set_random_seed

from tianyi.models.openvid_stdit import infer as openvid
from tianyi.models.video_diffusion import read_requests


def save_video(video, output, config):
    frames = (
        video.clamp_(-1, 1)
        .add_(1)
        .div_(2)
        .mul(255)
        .add_(0.5)
        .clamp_(0, 255)
        .permute(1, 2, 3, 0)
        .to("cpu", torch.uint8)
        .contiguous()
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "/opt/tianyi/ffmpeg44/bin/ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{config['width']}x{config['height']}",
            "-r",
            str(config["fps"]),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output),
        ],
        input=frames.numpy().tobytes(),
        check=True,
    )


@torch.no_grad()
def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(openvid.__file__).with_name("config.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, vae, encoder, scheduler, latent_size = openvid.load_pipeline(config)
    for request in requests:
        set_random_seed(seed=request["seed"])
        latents = scheduler.sample(
            model,
            encoder,
            z_size=(vae.out_channels, *latent_size),
            prompts=[request["prompt"]],
            device="cuda",
        )
        video = vae.decode(latents.to(torch.bfloat16))[0]
        save_video(video, Path(request["output"]), config)


if __name__ == "__main__":
    main()
