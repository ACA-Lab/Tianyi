"""Generate video from a text prompt and GLIGEN boxes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import DiffusionPipeline
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from PIL import Image

REPO = "longlian/text-to-video-lvd-zs"
REVISION = "25346f3d5b0e5926d6961025fb6338c53aa53c4f"
FRAMES = 8
FPS = 8


def load_pipeline(device="cuda"):
    snapshot = Path(snapshot_download(REPO, revision=REVISION))
    return DiffusionPipeline.from_pretrained(
        str(snapshot),
        custom_pipeline=str(snapshot / "lvd_pipeline.py"),
        trust_remote_code=True,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device)


@torch.inference_mode()
def generate(pipe, prompt, layout, seed, output):
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    boxes = layout.get("boxes_per_frame")
    if boxes is None:
        boxes = [layout["boxes"]] * FRAMES
    result = pipe(
        prompt=prompt,
        height=256,
        width=256,
        num_frames=FRAMES,
        num_inference_steps=16,
        guidance_scale=7.5,
        lvd_gligen_phrases=[layout["phrases"]] * FRAMES,
        lvd_gligen_boxes=boxes,
        generator=generator,
        output_type="np",
    )
    frames = np.asarray(result.frames)
    if frames.dtype != np.uint8:
        frames = np.rint(frames * 255).clip(0, 255).astype(np.uint8)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video([Image.fromarray(frame) for frame in frames], str(output), fps=FPS)


def main(load=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--layout", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.layout is None or args.output is None:
            parser.error("--prompt requires --layout and --output")
        requests = [
            {
                "prompt": args.prompt,
                "layout": json.loads(args.layout.read_text()),
                "seed": args.seed,
                "output": args.output,
            }
        ]
    pipe = load()
    for request in requests:
        generate(
            pipe,
            request["prompt"],
            request["layout"],
            request["seed"],
            Path(request["output"]),
        )


if __name__ == "__main__":
    main()
