"""Upscale a sequence of RGB frames with the LTX-Video latent spatial upsampler."""

import argparse
from pathlib import Path

import torch
from diffusers import LTXLatentUpsamplePipeline
from huggingface_hub import snapshot_download
from PIL import Image


def load_model(device="cuda"):
    checkpoint = snapshot_download(
        "Lightricks/ltxv-spatial-upscaler-0.9.7",
        revision="c96c168c2bd8bbc82c9fe8259e5f89f8b2ea293f",
        allow_patterns=["model_index.json", "latent_upsampler/*", "vae/*"],
    )
    pipe = LTXLatentUpsamplePipeline.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    pipe.vae.enable_tiling()
    pipe.vae.use_framewise_encoding = True
    pipe.vae.use_framewise_decoding = True
    pipe.vae.enable_slicing()
    return pipe


def decode(pipe, latents):
    timestep = (
        latents.new_zeros((latents.shape[0],))
        if pipe.vae.config.timestep_conditioning
        else None
    )
    video = pipe.vae.decode(latents, timestep, return_dict=False)[0]
    return pipe.video_processor.postprocess_video(video, output_type="pil")[0]


@torch.inference_mode()
def upscale(pipe, frames, seed, *, generator_device="cuda"):
    width, height = frames[0].size
    video = pipe.video_processor.preprocess_video(frames, height=height, width=width)
    latents = pipe.prepare_latents(
        video=video.to(device=pipe.device, dtype=torch.float32),
        batch_size=1,
        dtype=torch.float32,
        device=pipe.device,
        generator=torch.Generator(generator_device).manual_seed(seed),
    )
    vae = pipe.vae
    latents = pipe._denormalize_latents(
        latents, vae.latents_mean, vae.latents_std, vae.config.scaling_factor
    )
    return decode(pipe, pipe.latent_upsampler(latents.to(pipe.latent_upsampler.dtype)))


def save_frames(frames, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        frame.save(folder / f"frame_{index:03d}.png", compress_level=3)


def main(*, load=load_model, upscale_frames=upscale):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    files = sorted(
        path
        for path in args.input_dir.iterdir()
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    if len(files) % 8 != 1:
        parser.error("the LTX VAE requires 8k + 1 consecutive frames")
    frames = [Image.open(path).convert("RGB") for path in files]
    save_frames(upscale_frames(load(), frames, args.seed), args.output_dir)


if __name__ == "__main__":
    main()
