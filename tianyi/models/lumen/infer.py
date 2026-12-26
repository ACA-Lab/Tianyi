"""Relight a video with Lumen using a foreground mask video."""

import argparse
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader
from diffsynth import ModelManager, WanVideoPipeline, save_video
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

HEIGHT, WIDTH, FRAME_COUNT = 480, 832, 49
NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)
WAN_WEIGHTS = (
    "Wan2.1_VAE.pth",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth",
)


def load_pipeline(device):
    checkpoint = hf_hub_download(
        "Kunbyte/Lumen",
        "Lumen-T2V-1.3B-V1.0.ckpt",
        revision="988e9dd6b7d0d4ccad2caf71aabe85659b227cab",
    )
    base = Path(
        snapshot_download(
            "alibaba-pai/Wan2.1-Fun-1.3B-Control",
            revision="ce96ebd52b1134d2c8a903ceb491ab27aa1e5b7c",
            allow_patterns=[*WAN_WEIGHTS, "google/umt5-xxl/*"],
        )
    )
    manager = ModelManager(device="cpu")
    manager.load_models(
        [checkpoint, *(str(base / name) for name in WAN_WEIGHTS)],
        torch_dtype=torch.bfloat16,
    )
    pipe = WanVideoPipeline.from_model_manager(
        manager, torch_dtype=torch.bfloat16, device=device
    )
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    return pipe


def read_conditions(video_path, mask_path):
    video = VideoReader(str(video_path), width=WIDTH, height=HEIGHT)
    mask = VideoReader(str(mask_path), width=WIDTH, height=HEIGHT)
    if len(video) != len(mask):
        raise ValueError(
            f"Video and mask lengths differ ({len(video)} and {len(mask)})."
        )
    indices = np.linspace(0, len(video) - 1, FRAME_COUNT, dtype=int)
    original = video.get_batch(indices).asnumpy().astype(np.uint8)
    masks = mask.get_batch(indices).asnumpy()
    return original, np.where(masks >= 127, original, 0)


def relight(video, mask, prompt, seed, output, device):
    original, foreground = read_conditions(video, mask)
    pipe = load_pipeline(device)
    generated = pipe(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        control_video=foreground,
        height=HEIGHT,
        width=WIDTH,
        num_frames=FRAME_COUNT,
        num_inference_steps=50,
        seed=seed,
        tiled=True,
    )
    paired = [
        Image.fromarray(np.concatenate((source, np.asarray(result)), axis=1))
        for source, result in zip(original, generated, strict=True)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    save_video(paired, str(output), fps=16, quality=7)


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--mask", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    relight(args.video, args.mask, args.prompt, args.seed, args.output, device)


if __name__ == "__main__":
    main()
