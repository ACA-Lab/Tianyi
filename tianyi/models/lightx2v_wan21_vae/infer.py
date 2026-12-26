"""Reconstruct the first 17 frames of a video with LightX2V's Wan2.1 VAE."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

CONFIG = Path(__file__).with_name("config.json")


def load_model(config, *, device="cuda", vae_class=None):
    if vae_class is None:
        from comfy.ldm.wan.vae import WanVAE

        vae_class = WanVAE

    checkpoint = hf_hub_download(**config["checkpoint"])
    model = vae_class(dim=96, z_dim=16, temperal_downsample=[False, True, True])
    model.load_state_dict(load_file(checkpoint))
    return model.eval().to(device, dtype=torch.float32)


def read_frames(video, frame_count, size):
    capture = cv2.VideoCapture(str(video))
    frames = []
    try:
        for _ in range(frame_count):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(
                    f"{video} has fewer than {frame_count} decodable frames"
                )
            frames.append(
                cv2.cvtColor(cv2.resize(frame, tuple(size)), cv2.COLOR_BGR2RGB)
            )
    finally:
        capture.release()
    return np.stack(frames)


@torch.inference_mode()
def reconstruct(model, frames):
    pixels = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0)
    pixels = (
        pixels.to(next(model.parameters()).device, dtype=torch.float32)
        .div(127.5)
        .sub(1)
    )
    decoded = model.decode(model.encode(pixels))
    if decoded.shape != pixels.shape or not torch.isfinite(decoded).all():
        raise ValueError("Invalid VAE reconstruction")
    return (
        decoded[0]
        .permute(1, 2, 3, 0)
        .add(1)
        .mul(127.5)
        .clamp(0, 255)
        .round()
        .byte()
        .cpu()
        .numpy()
    )


def main(*, loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    frames = read_frames(args.video, **config["input"])
    result = reconstruct(loader(config), frames)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, reconstruction=result)


if __name__ == "__main__":
    main()
