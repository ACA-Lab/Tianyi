"""Generate the right stereo view of a monocular video with StereoPilot."""

import argparse
from hashlib import file_digest
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from utils.common import cache_video

from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"


def load_model():
    from models.StereoPilot import StereoPilotPipeline

    weights = hf_hub_download(
        "KlingTeam/StereoPilot",
        "StereoPilot.safetensors",
        revision="f589e22a5e75d9dc0ece1c2d431881f0fec14994",
    )
    with open(weights, "rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != "3b4df7bed09845d11bb90177ed5aacebeb270081ffd42d27c1d583075a2699d0":
        raise ValueError("Unexpected StereoPilot checkpoint SHA-256")
    base = snapshot_download(
        "Wan-AI/Wan2.1-T2V-1.3B",
        revision="37ec512624d61f7aa208f7ea8140a131f93afc9a",
        allow_patterns=[
            "config.json",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "Wan2.1_VAE.pth",
            "google/umt5-xxl/*",
        ],
    )
    model = StereoPilotPipeline(
        {
            "model": {
                "type": "stereopilot",
                "ckpt_path": base,
                "transformer_path": weights,
                "pretrained_path": weights,
                "dtype": torch.bfloat16,
                "transformer_dtype": torch.bfloat16,
            }
        }
    )
    model.load_diffusion_model()
    model.register_custom_op()
    model.transformer.eval().to(DEVICE)
    model.vae.model.to(DEVICE)
    model.vae.mean = model.vae.mean.to(DEVICE)
    model.vae.std = model.vae.std.to(DEVICE)
    model.text_encoder.model.to(DEVICE)
    return model


@torch.no_grad()
def generate(model, source, output, seed, domain):
    with source.with_suffix(".txt").open(encoding="utf-8") as file:
        prompt = file.readline().strip()
    video = model.sample(
        prompt=prompt,
        video_condition=str(source),
        size=(832, 480),
        frame_num=81,
        shift=5.0,
        sample_solver="unipc",
        sampling_steps=30,
        guide_scale=5.0,
        n_prompt="",
        seed=seed,
        domain_label=domain,
    )
    cache_video(
        tensor=video[None],
        save_file=str(output),
        fps=16,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--domain", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    videos = [args.video] if args.video else sorted(args.input_dir.glob("*.mp4"))
    if not videos:
        parser.error("--input-dir must contain MP4 inputs")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_precision()
    model = load_model()
    for seed, video in enumerate(videos, start=args.seed):
        generate(model, video, args.output_dir / video.name, seed, args.domain)


if __name__ == "__main__":
    main()
