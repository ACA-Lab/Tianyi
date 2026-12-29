"""Animate a caption with white contours on frames 0, 8 and 15."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import (
    AnimateDiffSparseControlNetPipeline,
    AutoencoderKL,
    MotionAdapter,
    SparseControlNetModel,
)
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image


def load_pipeline(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    pipe = AnimateDiffSparseControlNetPipeline.from_pretrained(
        snapshot_download(**config["base"]),
        controlnet=SparseControlNetModel.from_pretrained(
            snapshot_download(**config["control"]), variant="fp16", **options
        ),
        motion_adapter=MotionAdapter.from_pretrained(
            snapshot_download(**config["motion"]), variant="fp16", **options
        ),
        vae=AutoencoderKL.from_pretrained(
            snapshot_download(**config["vae"]), **options
        ),
        use_safetensors=True,
        **options,
    )
    pipe.enable_vae_slicing()
    pipe.to(device)
    lora = Path(hf_hub_download(**config["motion_lora"]))
    pipe.load_lora_weights(
        str(lora.parent),
        weight_name=lora.name,
        adapter_name="motion_lora",
        local_files_only=True,
    )
    pipe.fuse_lora(lora_scale=1.0)
    return pipe, config


@torch.inference_mode()
def animate(pipe, config, scribbles, prompt, seed, output, device="cuda"):
    frames = pipe(
        prompt=prompt,
        conditioning_frames=scribbles,
        generator=torch.Generator(device=device).manual_seed(seed),
        output_type="pil",
        **config["sampling"],
    ).frames[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    folder = output.with_name(output.stem + "-frames")
    folder.mkdir(exist_ok=True)
    for i, frame in enumerate(frames):
        frame.save(folder / f"{i:05d}.png", optimize=True)
    export_to_video(frames, str(output), fps=config["fps"])


def main(device="cuda", *, generator_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scribbles",
        type=Path,
        nargs=3,
        required=True,
        metavar=("FIRST", "MIDDLE", "LAST"),
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    controls = []
    for path in args.scribbles:
        with Image.open(path) as image:
            controls.append(image.convert("RGB"))
    pipeline, settings = load_pipeline(device)
    animate(
        pipeline,
        settings,
        controls,
        args.prompt,
        args.seed,
        args.output,
        generator_device or device,
    )


if __name__ == "__main__":
    main()
