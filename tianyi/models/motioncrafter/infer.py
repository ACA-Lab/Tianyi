"""Reconstruct point maps and scene flow using deterministic MotionCrafter."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from diffusers.training_utils import set_seed
from huggingface_hub import snapshot_download
from motioncrafter import (
    MotionCrafterDetermPipeline,
    UNetSpatioTemporalConditionModelVid2vid,
    UnifyAutoencoderKL,
)


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    vae_base = snapshot_download(**config["vae_base"])
    svd = snapshot_download(**config["svd"])
    unet = (
        UNetSpatioTemporalConditionModelVid2vid.from_pretrained(
            checkpoint, subfolder="unet_determ", torch_dtype=torch.float16
        )
        .requires_grad_(False)
        .to(device, dtype=torch.float16)
    )
    vae = (
        UnifyAutoencoderKL.from_pretrained(
            checkpoint,
            subfolder="geometry_motion_vae",
            base_vae=vae_base,
            torch_dtype=torch.float32,
        )
        .requires_grad_(False)
        .to(device, dtype=torch.float32)
    )
    pipe = MotionCrafterDetermPipeline.from_pretrained(
        svd, unet=unet, variant="fp16", torch_dtype=torch.float16
    ).to(device)
    pipe.enable_attention_slicing()
    return pipe, vae


def cover_frames(video, frame_count, height, width, device="cuda"):
    reader = VideoReader(str(video), ctx=cpu(0))
    pixels = reader.get_batch(list(range(min(frame_count, len(reader))))).asnumpy()
    frames = (
        torch.from_numpy(pixels.astype(np.float32) / 255).to(device).permute(0, 3, 1, 2)
    )
    original_height, original_width = frames.shape[-2:]
    scale = max(height / original_height, width / original_width)
    resized = (int(original_height * scale), int(original_width * scale))
    frames = F.interpolate(frames, resized, mode="bicubic", antialias=True).clamp(0, 1)
    y, x = (resized[0] - height) // 2, (resized[1] - width) // 2
    return frames[:, :, y : y + height, x : x + width]


@torch.inference_mode()
def reconstruct(
    model, video, output, *, frame_count=8, height=320, width=576, device="cuda"
):
    pipe, vae = model
    frames = cover_frames(video, frame_count, height, width, device)
    results = pipe(
        frames,
        vae,
        None,
        height=height,
        width=width,
        window_size=len(frames),
        decode_chunk_size=25,
        overlap=0,
    )
    point_map, valid_mask, *motion = results
    payload = {
        "point_map": point_map.cpu().numpy().astype(np.float16),
        "valid_mask": valid_mask.cpu().numpy().astype(np.bool_),
    }
    if motion:
        flow, mask = motion
        payload["scene_flow"] = flow.cpu().numpy().astype(np.float16)
        payload["deform_mask"] = mask.cpu().numpy().astype(np.bool_)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **payload)


def main(device="cuda", *, frame_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=576)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    reconstruct(
        load_model(device),
        args.video,
        args.output,
        frame_count=args.frames,
        height=args.height,
        width=args.width,
        device=frame_device or device,
    )


if __name__ == "__main__":
    main()
