"""Generate four views from a source image and text prompt."""

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.platforms.MLU_590.precision import set_precision

REPO_ID = "dylanebert/multi-view-diffusion"
REVISION = "3916e5568b2ee54ea8a81ce4961609158b2c464d"
RESOLUTION = 256
VIEW_COUNT = 4
DEVICE = "mlu:0"


def load_pipeline():
    set_precision()
    source = Path(snapshot_download(REPO_ID, revision=REVISION))
    spec = spec_from_file_location("imagedream_pipeline", source / "pipeline.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MVDreamPipeline.from_pretrained(
        source, torch_dtype=torch.float16, local_files_only=True
    )


@torch.inference_mode()
def generate(pipeline, image_path, prompt, seed):
    with Image.open(image_path) as source:
        rgb = source.convert("RGB").resize((RESOLUTION, RESOLUTION))
    image = np.asarray(rgb, dtype=np.float32) / 255.0
    result = pipeline(
        prompt=prompt,
        image=image,
        height=RESOLUTION,
        width=RESOLUTION,
        num_frames=VIEW_COUNT,
        num_inference_steps=20,
        guidance_scale=7.0,
        generator=torch.Generator(device=DEVICE).manual_seed(seed),
        output_type="pil",
        device=torch.device(DEVICE),
    )
    frames = result.images if hasattr(result, "images") else result
    if len(frames) == 1 and isinstance(frames[0], list):
        frames = frames[0]
    if len(frames) not in (VIEW_COUNT, VIEW_COUNT + 1):
        raise ValueError(f"Expected four views, got {len(frames)} frames")
    return [frame.convert("RGB") for frame in frames[:VIEW_COUNT]]


def save_views(views, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(views):
        frame.save(output_dir / f"{index:02d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    save_views(
        generate(load_pipeline(), args.image, args.prompt, args.seed), args.output_dir
    )


if __name__ == "__main__":
    main()
