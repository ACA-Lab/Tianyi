"""Edit a video with Lucy-Edit-Dev."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLWan, LucyEditPipeline
from diffusers.utils import export_to_video, load_video
from huggingface_hub import snapshot_download
from PIL import Image

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def load_pipeline(device="cuda"):
    weights = snapshot_download(
        **CONFIG["model"],
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    vae = AutoencoderKLWan.from_pretrained(
        weights, subfolder="vae", torch_dtype=torch.float32
    )
    pipeline = LucyEditPipeline.from_pretrained(
        weights, vae=vae, torch_dtype=torch.bfloat16
    )
    pipeline.enable_model_cpu_offload(device=device)
    return pipeline


@torch.inference_mode()
def edit_video(pipeline, source, prompt, negative_prompt, seed, output, fps=16):
    frames = load_video(str(source))
    width, height = frames[0].size
    if height % 16 or width % 16:
        raise ValueError("Lucy-Edit requires frame dimensions divisible by 16.")
    frame_count = 1 + 4 * ((len(frames) - 1) // 4)
    frames = frames[:frame_count]
    pad = -width % 32
    if pad:
        frames = [
            Image.fromarray(
                np.pad(np.asarray(frame), ((0, 0), (0, pad), (0, 0)), mode="reflect")
            )
            for frame in frames
        ]
    result = pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        video=frames,
        height=height,
        width=width + pad,
        num_frames=frame_count,
        num_inference_steps=CONFIG["num_inference_steps"],
        guidance_scale=CONFIG["guidance_scale"],
        generator=torch.Generator(device="cpu").manual_seed(seed),
    ).frames[0]
    if pad:
        result = [np.asarray(frame)[:, :width, :] for frame in result]
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(result, str(output), fps=fps)


def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=CONFIG["fps"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    edit_video(
        load_pipeline(device),
        args.video,
        args.prompt,
        args.negative_prompt,
        args.seed,
        args.output,
        args.fps,
    )


if __name__ == "__main__":
    main()
