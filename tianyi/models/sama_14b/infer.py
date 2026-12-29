"""Edit a source video using SAMA-14B and a text instruction."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from infer_sh import inference as sama

PREFIX = "[Video edit]"
MAX_FRAMES = 49
HEIGHT = 480
WIDTH = 832


def load_pipeline(device):
    checkpoint = hf_hub_download(
        "syxbb/SAMA-14B",
        "sama_14b_ema.safetensors",
        revision="a91358332decca9adc7d0b77dc9345629cbf0852",
    )
    base = snapshot_download(
        "Wan-AI/Wan2.1-T2V-14B",
        revision="a064a6c71f5be440641209c07bf2a5ce7a2ff5e4",
        allow_patterns=[
            "diffusion_pytorch_model-*-of-00006.safetensors",
            "Wan2.1_VAE.pth",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "google/umt5-xxl/*",
        ],
    )
    return sama.init_pipeline(device, "", checkpoint, base)


def generate(pipe, source, prompt, seed, output):
    resolutions = sama.get_all_resolution(
        HEIGHT * WIDTH, factor=32, min_ar=0.5, max_ar=2.0
    )
    frames = sama.load_clip_frames(
        str(source),
        height=HEIGHT,
        width=WIDTH,
        max_frames=MAX_FRAMES,
        resolutions=resolutions,
    )
    if not frames:
        raise ValueError(f"No video frames decoded from {source}")
    frames, _ = sama.ensure_4k_plus_1_frames(frames)
    width, height = frames[0].size
    video = pipe(
        prompt=f"{PREFIX} {prompt}",
        negative_prompt=PREFIX,
        source_video=frames,
        num_frames=len(frames),
        seed=seed,
        height=height,
        width=width,
        tiled=True,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fps = sama.detect_video_fps(str(source)) or 20.0
    sama.save_video(video, str(output), fps=fps, quality=5)


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--requests", type=Path, help="JSONL with source, prompt, seed and output"
    )
    mode.add_argument("--source", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [
            json.loads(line)
            for line in args.requests.read_text().splitlines()
            if line.strip()
        ]
    else:
        if args.prompt is None or args.output is None:
            parser.error("--source requires --prompt and --output")
        requests = [
            dict(
                source=args.source,
                prompt=args.prompt,
                seed=args.seed,
                output=args.output,
            )
        ]

    pipe = load_pipeline(device)
    for request in requests:
        generate(pipe, **request)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        elif device.startswith("npu"):
            torch.npu.empty_cache()


if __name__ == "__main__":
    main()
