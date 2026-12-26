"""Generate a 32-frame pose-conditioned video on MetaX C500."""

import argparse
from functools import partial
from pathlib import Path

import torch
from accelerate.utils import set_seed
from diffusers.models.attention import CrossAttention
from followyourpose.models.attention import BasicTransformerBlock
from followyourpose.util import save_videos_grid
from torchvision import transforms

from tianyi.models.followyourpose.infer import load_pipeline

from .sdpa import attention


def enable_spatial_attention(block, enabled):
    block.attn1._use_memory_efficient_attention_xformers = enabled
    if block.attn2 is not None:
        block.attn2._use_memory_efficient_attention_xformers = enabled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-video", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--xformers", action="store_true", help="Use xFormers for the A100 reference."
    )
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    if not args.xformers:
        transforms.Resize = partial(transforms.Resize, antialias=True)
        BasicTransformerBlock.set_use_memory_efficient_attention_xformers = (
            enable_spatial_attention
        )
        CrossAttention._memory_efficient_attention_xformers = attention
    set_seed(args.seed)
    pipe = load_pipeline()
    result = pipe(
        args.prompt,
        skeleton_path=str(args.pose_video),
        frame_skeleton_stride=5,
        video_length=32,
        height=512,
        width=512,
        num_inference_steps=50,
        guidance_scale=12.5,
        generator=torch.Generator(device="cuda").manual_seed(args.seed),
    )
    save_videos_grid(result.videos, str(args.output.resolve()), fps=8)


if __name__ == "__main__":
    main()
