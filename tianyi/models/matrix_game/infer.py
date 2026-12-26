import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import load_image
from diffusers.video_processor import VideoProcessor
from huggingface_hub import snapshot_download
from parallel_infer import MatrixGameVideoSampler, resizecrop
from tools.visualize import save_video


def load_sampler():
    root = Path(
        snapshot_download(
            "Skywork/Matrix-Game",
            revision="6de128116624c07e6ab3ca341978e3e582b67638",
            allow_patterns=["dit/*", "text_encoder_i2v/*", "vae/*"],
        )
    )
    settings = argparse.Namespace(
        vae_path=str(root / "vae"),
        text_encoder_path=str(root),
        vae_precision="bf16",
        text_encoder_precision="bf16",
        use_cpu_offload=True,
        denoise_type="flow",
        flow_shift=15.0,
        flow_reverse=True,
        flow_solver="euler",
        num_pre_frames=5,
        ulysses_degree=1,
        ring_degree=1,
    )
    return MatrixGameVideoSampler.from_pretrained(root / "dit", args=settings)


@torch.no_grad()
def generate(sampler, image, controls, output, seed):
    width, height = 832, 480
    image = resizecrop(load_image(str(image)), height, width)
    scale = 2 ** (len(sampler.pipeline.vae.config.block_out_channels) - 1)
    initial = VideoProcessor(vae_scale_factor=scale).preprocess(
        image, height=height, width=width
    )
    initial = initial.repeat(1 + sampler.args.num_pre_frames, 1, 1, 1)
    keyboard = torch.tensor(controls["keyboard"], dtype=torch.float32).to(
        sampler.device, torch.bfloat16
    )[None]
    mouse = torch.tensor(controls["mouse"], dtype=torch.float32).to(
        sampler.device, torch.bfloat16
    )[None]
    video = sampler.predict(
        prompt="N.o.n.e.",
        height=height,
        width=width,
        video_length=keyboard.shape[1],
        keyboard_condition=keyboard,
        mouse_condition=mouse,
        initial_image=initial,
        num_inference_steps=30,
        guidance_scale=6,
        negative_prompt=["N.o.n.e."],
        embedded_guidance_scale=4.5,
        vae_ver="884-16c-hy",
        enable_tiling=True,
        i2v_type="refiner",
        semantic_images=image,
        args=sampler.args,
        seed=seed,
    )["samples"][0]
    frames = (
        (video.permute(1, 2, 3, 0) * 255).contiguous().cpu().numpy().astype(np.uint8)
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_video(frames, str(output), fps=16)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a Matrix-Game video from an image and keyboard/mouse controls."
    )
    parser.add_argument(
        "--jobs",
        type=Path,
        required=True,
        help="JSON list of image, controls, output and optional seed.",
    )
    jobs = json.loads(parser.parse_args().jobs.read_text())
    sampler = load_sampler()
    for job in jobs:
        generate(
            sampler, job["image"], job["controls"], job["output"], job.get("seed", 42)
        )


if __name__ == "__main__":
    main()
