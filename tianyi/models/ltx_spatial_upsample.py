"""Generate LTX video with latent upsampling between two denoising passes."""

import json
from pathlib import Path

import torch
from diffusers import LTXConditionPipeline, LTXLatentUpsamplePipeline
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import read_requests, write_video


def load_pipelines(config, *, device="cuda", prepare=None):
    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = LTXConditionPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
    )
    upscaler = LTXLatentUpsamplePipeline.from_pretrained(
        snapshot_download(**config["upscaler"]),
        vae=pipe.vae,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    if prepare is not None:
        prepare(pipe)
    pipe.enable_model_cpu_offload(device=device)
    upscaler.to(device)
    pipe.vae.enable_tiling()
    return pipe, upscaler


@torch.inference_mode()
def generate_video(pipe, upscaler, request, config):
    common = {
        "prompt": request["prompt"],
        "negative_prompt": config["negative_prompt"],
        "num_frames": config["num_frames"],
    }
    seed = request["seed"]
    latents = pipe(
        **common,
        **config["first_pass"],
        generator=torch.Generator("cpu").manual_seed(seed),
        output_type="latent",
    ).frames
    latents = upscaler(latents=latents, output_type="latent").frames
    frames = pipe(
        **common,
        **config["second_pass"],
        latents=latents,
        generator=torch.Generator("cpu").manual_seed(seed),
        output_type="pil",
    ).frames[0]
    size = (config["width"], config["height"])
    return (frame.resize(size) for frame in frames)


def run_cli(config_path, description, *, device="cuda", prepare=None):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    pipe, upscaler = load_pipelines(config, device=device, prepare=prepare)
    for request in requests:
        frames = generate_video(pipe, upscaler, request, config)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, str(output), config["fps"])
