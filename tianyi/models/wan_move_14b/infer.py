"""Generate a track-conditioned video with Wan-Move 14B."""

import argparse
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

WIDTH, HEIGHT = 640, 368
FRAMES = 81


def load_model():
    from wan import WanMove
    from wan.configs import WAN_CONFIGS

    checkpoint = snapshot_download(
        "Ruihang/Wan-Move-14B-480P",
        revision="63a21fd3f4f1e6c6104e29f6b8d9b8ce3d635456",
        allow_patterns=[
            "config.json",
            "diffusion_pytorch_model*",
            "*.pth",
            "google/umt5-xxl/*",
            "xlm-roberta-large/*",
        ],
    )
    return WanMove(config=WAN_CONFIGS["wan-move-i2v"], checkpoint_dir=checkpoint)


def generate(model, image, track, visibility, prompt, seed, output):
    from wan.utils.utils import cache_video

    with Image.open(image) as source:
        width, height = source.size
        first_frame = source.convert("RGB").resize(
            (WIDTH, HEIGHT), Image.Resampling.BICUBIC
        )
    coordinates = np.load(track).astype(np.float32, copy=True)
    coordinates[..., 0] *= WIDTH / width
    coordinates[..., 1] *= HEIGHT / height
    video = model.generate(
        prompt,
        first_frame,
        coordinates,
        np.load(visibility),
        frame_num=FRAMES,
        shift=3.0,
        sample_solver="unipc",
        sampling_steps=40,
        guide_scale=5.0,
        seed=seed,
        offload_model=True,
        eval_bench=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if cache_video(video[None], save_file=str(output), fps=16, nrow=1) is None:
        raise OSError(f"Unable to write {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--track", type=Path, required=True)
    parser.add_argument("--visibility", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(
        load_model(),
        args.image,
        args.track,
        args.visibility,
        args.prompt,
        args.seed,
        args.output,
    )


if __name__ == "__main__":
    main()
