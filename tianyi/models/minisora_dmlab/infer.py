"""Sample unconditional DeepMind Lab clips with MiniSora."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import imageio.v2 as imageio
import torch
from huggingface_hub import snapshot_download
from minisora.models import DiTPipeline


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--output", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"seed": args.seed, "output": args.output}]
    )
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = DiTPipeline.from_pretrained(
        snapshot_download(**config["model"]),
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device)
    fps = config["fps"]
    with torch.inference_mode():
        for row in requests:
            generator = torch.Generator(device=device).manual_seed(row["seed"])
            video = (
                pipe(
                    batch_size=1,
                    num_inference_steps=config["num_inference_steps"],
                    height=config["height"],
                    width=config["width"],
                    num_frames=config["num_frames"],
                    generator=generator,
                )
                .latents[0]
                .detach()
                .float()
                .cpu()
            )
            frames = (
                ((video + 1) * 127.5).clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0)
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            with imageio.get_writer(
                str(output),
                fps=float(Fraction(fps)),
                codec="libx264",
                quality=8,
                macro_block_size=None,
                input_params=["-r", fps],
                output_params=["-r", fps],
            ) as writer:
                for frame in frames:
                    writer.append_data(frame.numpy())


if __name__ == "__main__":
    main()
