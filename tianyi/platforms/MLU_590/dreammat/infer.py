"""Generate a DreamMat image from 22 geometry and lighting channels on MLU590."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
)
from dreammat_unipc import UniPCMultistepScheduler
from huggingface_hub import snapshot_download

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

from . import clip, layers

BASE = "Manojb/stable-diffusion-2-1-base"
BASE_REVISION = "0094d483a120f3f33dafbd187ea4aa60d10de75c"
CHECKPOINT = "v2-1_512-ema-pruned.ckpt"
CONTROLNET = "zzzyuqing/light-geo-controlnet"
CONTROL_REVISION = "6f60034c99287850177c596c458d6eca28f612af"
MATERIALS = ("m0.0r0.0", "m0.0r0.5", "m0.0r1.0", "m1.0r0.0", "m1.0r0.5", "m1.0r1.0")


class LightningCheckpointMetadata:
    """Training metadata attached to the original SD2.1 checkpoint."""


def load_pipeline():
    set_precision()
    torch.set_num_threads(4)
    base = Path(
        snapshot_download(
            BASE,
            revision=BASE_REVISION,
            allow_patterns=[
                CHECKPOINT,
                "model_index.json",
                "*/*.json",
                "tokenizer/merges.txt",
            ],
        )
    )
    control = snapshot_download(
        CONTROLNET,
        revision=CONTROL_REVISION,
        allow_patterns=["config.json", "diffusion_pytorch_model.bin"],
    )
    model = ControlNetModel.from_pretrained(
        control, torch_dtype=torch.float16, use_safetensors=False
    )
    # Diffusers reads only the state dict. The checkpoint also carries training metadata.
    with torch.serialization.safe_globals(
        [
            (
                LightningCheckpointMetadata,
                "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint",
            ),
            (np.core.multiarray.scalar, "numpy.core.multiarray.scalar"),
            np.dtype,
            np.dtypes.Float64DType,
        ]
    ):
        pipeline = StableDiffusionControlNetPipeline.from_single_file(
            str(base / CHECKPOINT),
            config=str(base),
            controlnet=model,
            torch_dtype=torch.float16,
            local_files_only=True,
            safety_checker=None,
            requires_safety_checker=False,
        )
    pipeline.scheduler = UniPCMultistepScheduler.from_config(pipeline.scheduler.config)
    pipeline.to("mlu:0")
    pipeline.enable_attention_slicing()
    clip.install(pipeline.text_encoder)
    layers.install(pipeline.controlnet)
    layers.install(pipeline.unet)
    return pipeline


def read_image(path, mode):
    image = cv2.imread(str(path), mode)
    if image is None:
        raise FileNotFoundError(path)
    return image


def load_rgb(path):
    image = read_image(path, cv2.IMREAD_UNCHANGED)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        image[image[..., 3] == 0] = 0
        image = image[..., :3]
    if image.shape[:2] != (512, 512):
        image = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def load_depth(path):
    depth = read_image(path, cv2.IMREAD_ANYDEPTH).astype(np.float32) / 1000.0
    if depth.shape != (512, 512):
        depth = cv2.resize(depth, (512, 512), interpolation=cv2.INTER_NEAREST)
    mask = depth > 0
    if not mask.any():
        raise ValueError(f"Empty depth mask in {path}")
    inverse = 1.0 / (depth[mask] + 1e-6)
    depth[mask] = (
        0.7 * (inverse - inverse.min()) / (inverse.max() - inverse.min() + 1e-6) + 0.3
    )
    return depth[..., None]


@torch.inference_mode()
def generate(pipeline, controls, prompt, seed):
    depth = load_depth(controls / "depth/000.png")
    normal = load_rgb(controls / "normal/000.png")
    lights = [
        load_rgb(controls / "light" / f"000_{material}_env1.png")
        for material in MATERIALS
    ]
    image = torch.from_numpy(
        np.concatenate([depth, normal, *lights], axis=-1).transpose(2, 0, 1)
    )[None]
    noise, _ = normal_noise(seed, 4 * 64 * 64)
    latents = torch.from_numpy(noise.astype(np.float16)).view(1, 4, 64, 64).to("mlu:0")
    return pipeline(
        prompt,
        image=image.to(device="mlu:0", dtype=torch.float16),
        num_inference_steps=25,
        guidance_scale=7.5,
        controlnet_conditioning_scale=1.0,
        latents=latents,
    ).images[0]


def main():
    parser = argparse.ArgumentParser(
        description="Generate an image from DreamMat geometry and lighting maps."
    )
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = generate(load_pipeline(), args.controls, args.prompt, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
