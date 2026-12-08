"""Generate four image-conditioned views using the ImageDream Diffusers port."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from imagedream_diffusers import MVDreamPipeline
from PIL import Image

HERE = Path(__file__).parent


def load_pipeline(config, unet_class=None):
    torch.set_num_threads(4)
    checkpoint = snapshot_download(**config["checkpoint"])
    components = {}
    if unet_class is not None:
        components["unet"] = unet_class.from_pretrained(
            checkpoint,
            subfolder="unet",
            torch_dtype=torch.float16,
            local_files_only=True,
        )
    return MVDreamPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.float16, local_files_only=True, **components
    )


@torch.inference_mode()
def generate(pipe, image, prompt, seed, sampling):
    with Image.open(image) as source:
        pixels = (
            np.asarray(
                source.convert("RGB").resize((sampling["width"], sampling["height"])),
                dtype=np.float32,
            )
            / 255.0
        )
    views = pipe(
        prompt=prompt,
        image=pixels,
        generator=torch.Generator("cuda:0").manual_seed(seed),
        output_type="pil",
        **sampling,
    )
    # Pixel conditioning decodes an extra reference-view latent.
    return views[: sampling["num_frames"]]


def main(pipeline_loader=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument(
        "--requests", type=Path, help="JSON array of image, prompt, seed and output_dir"
    )
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/multi_view_diffusion")
    )
    args = parser.parse_args()
    requests = (
        json.loads(args.requests.read_text())
        if args.requests
        else [
            {
                "image": args.image,
                "prompt": args.prompt,
                "seed": args.seed,
                "output_dir": args.output_dir,
            }
        ]
    )
    config = json.loads((HERE / "config.json").read_text())
    pipe = pipeline_loader(config)
    for request in requests:
        views = generate(
            pipe,
            request["image"],
            request["prompt"],
            request["seed"],
            config["sampling"],
        )
        if len(views) != config["sampling"]["num_frames"]:
            raise ValueError(
                f"Expected {config['sampling']['num_frames']} views, got {len(views)}"
            )
        output = Path(request["output_dir"])
        output.mkdir(parents=True, exist_ok=True)
        for index, view in enumerate(views):
            view.convert("RGB").save(output / f"{index:02d}.png")


if __name__ == "__main__":
    main()
