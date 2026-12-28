"""Generate unconditional histology patches with WSI Generator."""

import argparse
from pathlib import Path

import torch
from diffusers import DDPMPipeline

BATCH_SIZE = 4
STEPS = 250
SEED = 42
MODEL_ID = "kaveh/wsi_generator"
REVISION = "6415238fa84cccb59e77104d955bc9d4d817d26d"


def load_model(device="cuda"):
    torch.set_num_threads(4)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    model = DDPMPipeline.from_pretrained(
        MODEL_ID, revision=REVISION, use_safetensors=False
    ).to(device)
    model.set_progress_bar_config(disable=True)
    return model


def generate(model, start, count, output):
    for batch_start in range(start, start + count, BATCH_SIZE):
        positions = range(batch_start, min(batch_start + BATCH_SIZE, start + count))
        generators = [
            torch.Generator("cpu").manual_seed(SEED + position)
            for position in positions
        ]
        images = model(
            batch_size=len(positions), num_inference_steps=STEPS, generator=generators
        ).images
        for position, image in zip(positions, images, strict=True):
            image.convert("RGB").save(output / f"{position:06d}.png")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("--start must be nonnegative and --count must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def main(device="cuda"):
    args = parse_args()
    generate(load_model(device), args.start, args.count, args.output_dir)


if __name__ == "__main__":
    main()
