"""Generate a talking portrait from an image, prompt and audio."""

import argparse
import json
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch.hub import download_url_to_file, get_dir

from tianyi.models.video_diffusion import parse_video_requests


def author_audio(source):
    cache = Path(get_dir()) / "livetalk"
    cache.mkdir(parents=True, exist_ok=True)
    audio = cache / f"{source['sha256']}.wav"
    if not audio.is_file():
        download_url_to_file(source["url"], str(audio), hash_prefix=source["sha256"])
    return audio


def load_pipeline(config, device):
    source = Path(os.environ["LIVETALK_SOURCE"])
    model = Path(snapshot_download(**config["checkpoint"]))
    wan = Path(snapshot_download(**config["wan"]))
    wav2vec = snapshot_download(**config["wav2vec"])

    # Both author modules read the same YAML during import.
    argv = sys.argv
    sys.argv = [argv[0], "--config", str(source / "configs/causal_inference.yaml")]
    try:
        from scripts.inference_example import CausalInferencePipeline, args
    finally:
        sys.argv = argv

    args.dit_path = str(model / "model.safetensors")
    args.text_encoder_path = str(wan / "models_t5_umt5-xxl-enc-bf16.pth")
    args.vae_path = str(wan / "Wan2.1_VAE.pth")
    args.wav2vec_path = wav2vec
    pipe = CausalInferencePipeline(args, torch.device("cpu"))
    pipe.to(device)
    pipe.device = torch.device(device)
    pipe.denoising_step_list = pipe.denoising_step_list.to(
        device=pipe.device, dtype=pipe.dtype
    )
    return pipe


@torch.no_grad()
def generate(pipe, request, audio, *, noise_source=None):
    args = pipe.args
    latents = (int(args.video_duration) * int(args.fps) + 4) // 4
    height, width = args.image_sizes_720[0]
    seed = request["seed"]
    torch.manual_seed(seed)
    torch.get_device_module(pipe.device).manual_seed_all(seed)
    shape = (1, latents, 16, height // 8, width // 8)
    if noise_source is None:
        noise = torch.randn(shape, device=pipe.device, dtype=pipe.dtype)
    else:
        pipe.draw_noise = noise_source(seed, device=pipe.device, dtype=pipe.dtype)
        noise = pipe.draw_noise(shape)
    video = pipe(
        noise=noise,
        text_prompts=request["prompt"],
        image_path=str(request["image"]),
        audio_path=str(audio),
        initial_latent=None,
        return_latents=False,
    )
    frames = (video[0].permute(0, 2, 3, 1).detach().float().cpu().numpy() * 255).astype(
        np.uint8
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(
        str(output),
        frames,
        fps=args.fps,
        codec="libx264",
        macro_block_size=None,
        ffmpeg_params=["-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"],
    )


def main(*, device="cuda:0", noise_source=None):
    parser = argparse.ArgumentParser(description=__doc__)
    audio_group = parser.add_mutually_exclusive_group(required=True)
    audio_group.add_argument("--audio", type=Path)
    audio_group.add_argument("--author-audio", action="store_true")
    args, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    audio = author_audio(config["author_audio"]) if args.author_audio else args.audio
    pipe = load_pipeline(config, device)
    for request in requests:
        generate(pipe, request, audio, noise_source=noise_source)


if __name__ == "__main__":
    main()
