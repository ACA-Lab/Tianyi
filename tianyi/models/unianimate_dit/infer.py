"""Animate a reference image with the UniAnimate-DiT pose-conditioned pipeline."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffsynth import ModelManager, WanUniAnimateVideoPipeline, save_video
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from torchvision.transforms.functional import InterpolationMode, resize

MODEL = "ZheWang123/UniAnimate-DiT"
REVISION = "77f855e096ca9b1d62387bfd0c3fb2a9691702cf"
LORA = "UniAnimate-Wan2.1-14B-Lora-12000.ckpt"
BASE = "Wan-AI/Wan2.1-I2V-14B-720P"
BASE_REVISION = "8823af45fcc58a8aa999a54b04be9abc7d2aac98"
CLIP = "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
T5 = "models_t5_umt5-xxl-enc-bf16.pth"
VAE = "Wan2.1_VAE.pth"
SHARDS = [f"diffusion_pytorch_model-{i:05d}-of-00007.safetensors" for i in range(1, 8)]


def load_pipeline(device="cuda"):
    base = Path(
        snapshot_download(
            BASE,
            revision=BASE_REVISION,
            allow_patterns=[*SHARDS, CLIP, T5, VAE, "google/umt5-xxl/*"],
        )
    )
    lora = hf_hub_download(MODEL, LORA, revision=REVISION)
    manager = ModelManager(device="cpu")
    manager.load_models([str(base / CLIP)], torch_dtype=torch.float32)
    manager.load_models(
        [[str(base / name) for name in SHARDS], str(base / T5), str(base / VAE)],
        torch_dtype=torch.bfloat16,
    )
    manager.load_lora_v2(lora, lora_alpha=1.0)
    pipeline = WanUniAnimateVideoPipeline.from_model_manager(
        manager, torch_dtype=torch.bfloat16, device=device
    )
    pipeline.enable_vram_management(num_persistent_param_in_dit=6_000_000_000)
    return pipeline


def pose_frame(path):
    with Image.open(path) as image:
        rgb = resize(
            image.convert("RGB"), (480, 832), interpolation=InterpolationMode.BILINEAR
        )
    return torch.from_numpy(np.array(rgb))


def generate(pipeline, request):
    with Image.open(request["image"]) as image:
        reference = image.convert("RGB")
    pose_dir = Path(request["pose"])
    poses = [pose_frame(pose_dir / f"{i:04d}.jpg") for i in range(81)]
    seed = request["seed"]
    torch.manual_seed(seed)
    random.seed(seed)
    video = pipeline(
        prompt=request["prompt"],
        negative_prompt=request["negative_prompt"],
        input_image=reference,
        num_inference_steps=50,
        cfg_scale=1.5,
        seed=seed,
        tiled=True,
        tea_cache_l1_thresh=None,
        tea_cache_model_id=None,
        dwpose_data=torch.stack(poses).permute(3, 0, 1, 2).float(),
        random_ref_dwpose=poses[0],
        height=480,
        width=832,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    save_video(video, str(output), fps=15, quality=5)


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    args = parser.parse_args()
    pipeline = load_pipeline(device)
    for line in args.requests.read_text().splitlines():
        generate(pipeline, json.loads(line))


if __name__ == "__main__":
    main()
