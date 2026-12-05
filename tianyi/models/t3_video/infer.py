"""Generate native 4K clips with T3-Video's Wan2.1 1.3B checkpoint."""

import argparse
import json
from pathlib import Path

import torch
from diffsynth import load_state_dict, save_video
from diffsynth.pipelines.wan_video_new import ModelConfig, WanVideoPipeline
from huggingface_hub import hf_hub_download, snapshot_download

MODEL = "APRIL-AIGC/T3-Video"
REVISION = "61288677b138afd081e057449c14e86586d72c1a"
BASE = "Wan-AI/Wan2.1-T2V-1.3B"
BASE_REVISION = "37ec512624d61f7aa208f7ea8140a131f93afc9a"
BASE_FILES = (
    "models_t5_umt5-xxl-enc-bf16.pth",
    "diffusion_pytorch_model.safetensors",
    "Wan2.1_VAE.pth",
)

NEGATIVE_PROMPT = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"


def load_pipeline():
    base = Path(
        snapshot_download(
            BASE,
            revision=BASE_REVISION,
            allow_patterns=[*BASE_FILES, "google/umt5-xxl/*"],
        )
    )
    checkpoint = hf_hub_download(
        MODEL, "T3-Video-Wan2.1-T2V-1.3B.safetensors", revision=REVISION
    )
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path=str(base / name), offload_device="cpu")
            for name in BASE_FILES
        ],
        tokenizer_config=ModelConfig(path=str(base / "google/umt5-xxl")),
        redirect_common_files=False,
    )
    pipe.dit.load_state_dict(load_state_dict(checkpoint))
    pipe.enable_vram_management()
    return pipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.requests.read_text().splitlines()]
    pipe = load_pipeline()
    for row in rows:
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        video = pipe(
            prompt=row["prompt"],
            negative_prompt=NEGATIVE_PROMPT,
            seed=row["seed"],
            height=2176,
            width=3840,
            num_frames=81,
            tiled=True,
            tile_size=(68, 120),
            tile_stride=(34, 60),
            cfg_scale=5.0,
            cfg_merge=False,
            num_inference_steps=50,
        )
        save_video(video, str(output), fps=16, quality=8)


if __name__ == "__main__":
    main()
