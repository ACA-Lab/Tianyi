"""Continue eight RGB frames using the VidXTend video diffusion pipeline."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from vidxtend import VidXTendPipeline
from vidxtend.utils import fit_image

MODEL = Path(__file__).with_name("config.json")


def load_pipeline(*, device="cuda", offload=True, pipeline_class=VidXTendPipeline):
    config = json.loads(MODEL.read_text())
    checkpoint = snapshot_download(**config["weights"])
    clip = hf_hub_download(**config["image_encoder"])
    pipeline = pipeline_class.from_pretrained(
        checkpoint,
        variant="fp16",
        torch_dtype=torch.float16,
        image_encoder_version=clip,
    )
    pipeline.set_use_memory_efficient_attention_xformers()
    pipeline.to(torch.float16)
    if offload:
        pipeline.enable_model_cpu_offload(gpu_id=0, device=device)
    else:
        pipeline.to(device)
    pipeline.enable_vae_slicing()
    return pipeline, config["sampling"]


def fit_frames(paths, size):
    images = []
    for path in paths:
        with Image.open(path) as frame:
            images.append(frame.convert("RGB"))
    return fit_image(images, width=size, height=size, fit="cover", anchor="top-left")


@torch.inference_mode()
def extend(pipeline, settings, paths, prompt, seed, *, device="cuda"):
    if len(paths) != 8:
        raise ValueError("VidXTend requires eight conditioning frames")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    size = pipeline.unet.config.sample_size * pipeline.vae_scale_factor
    conditioning = fit_frames(paths, size)
    generator = torch.Generator(device=device).manual_seed(seed)
    result = pipeline(
        prompt=prompt,
        image=conditioning,
        input_frames_conditioning=conditioning[:1],
        generator=generator,
        output_type="pil",
        **settings,
    ).frames
    if len(result) != 16:
        raise ValueError(
            f"Expected 16 frames including the context, received {len(result)}"
        )
    return result[8:]


def save_frames(frames, output):
    output.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(frames):
        frame.convert("RGB").save(output / f"{i:03d}.png")


def main(*, device="cuda", loader=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, nargs=8, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    pipeline, settings = loader(device=device)
    save_frames(
        extend(pipeline, settings, args.frames, args.prompt, args.seed, device=device),
        args.output_dir,
    )


if __name__ == "__main__":
    main()
