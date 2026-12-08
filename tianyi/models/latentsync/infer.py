"""Synchronize a face video with an audio track using LatentSync."""

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path("/opt/tianyi/latentsync")
MODEL = {
    "repo_id": "ByteDance/LatentSync",
    "revision": "405eda8eab9f65c1a6e0c292a5dee5a08089e2ae",
}
VAE = {
    "repo_id": "stabilityai/sd-vae-ft-mse",
    "revision": "31f26fdeee1355a5c34592e401dd41e45d25a493",
}


def load_pipeline(work, model, device):
    import torch
    from diffusers import AutoencoderKL, DDIMScheduler
    from huggingface_hub import hf_hub_download, snapshot_download
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature
    from omegaconf import OmegaConf

    config = OmegaConf.load(SOURCE / "configs/unet/second_stage.yaml")
    scheduler = DDIMScheduler.from_pretrained(str(SOURCE / "configs"))
    checkpoints = work / "hub/checkpoints"
    checkpoints.mkdir(parents=True)
    torch.hub.set_dir(str(checkpoints.parent))
    for name in ("2DFAN4-cd938726ad.zip", "s3fd-619a316812.pth"):
        (checkpoints / name).symlink_to(
            hf_hub_download(**model, filename=f"auxiliary/{name}")
        )

    dtype = torch.float16
    vae_dir = snapshot_download(
        **VAE, allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"]
    )
    vae = AutoencoderKL.from_pretrained(vae_dir, torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(config.model),
        hf_hub_download(**model, filename="latentsync_unet.pt"),
        device="cpu",
    )
    unet.to(dtype=dtype)
    audio_encoder = Audio2Feature(
        model_path=hf_hub_download(**model, filename="whisper/tiny.pt"),
        device=device,
        num_frames=config.data.num_frames,
    )
    pipeline = LipsyncPipeline(
        vae=vae, audio_encoder=audio_encoder, unet=unet, scheduler=scheduler
    )
    return pipeline.to(device), config.data


def generate(requests, steps, guidance, model, device):
    import torch
    from accelerate.utils import set_seed

    with TemporaryDirectory(prefix="latentsync-") as directory:
        work = Path(directory)
        (work / "latentsync").symlink_to(
            SOURCE / "latentsync", target_is_directory=True
        )
        pipeline, config = load_pipeline(work, model, device)
        current = Path.cwd()
        os.chdir(work)
        try:
            for request in requests:
                set_seed(request["seed"])
                video = work / "synced.mp4"
                pipeline(
                    video_path=str(request["video"]),
                    audio_path=str(request["audio"]),
                    video_out_path=str(video),
                    num_frames=config.num_frames,
                    height=config.resolution,
                    width=config.resolution,
                    video_fps=25,
                    audio_sample_rate=16000,
                    num_inference_steps=steps,
                    guidance_scale=guidance,
                    weight_dtype=torch.float16,
                )
                output = request["output"]
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(video, output)
        finally:
            os.chdir(current)


def main(model=MODEL, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance", type=float, default=1.5)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.audio and args.output:
        requests = [vars(args)]
    else:
        parser.error("--video requires --audio and --output")
    for request in requests:
        for key in ("video", "audio", "output"):
            request[key] = Path(request[key]).resolve()
    generate(requests, args.steps, args.guidance, model, device)


if __name__ == "__main__":
    main()
