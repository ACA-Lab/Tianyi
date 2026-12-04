"""Edit images with the VAREdit 2B checkpoint and the author's sampler."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download
from infer import generate_image, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="/outputs/varedit.png")
    args = parser.parse_args()
    if args.image and args.prompt is None:
        parser.error("--image requires --prompt")

    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    snapshot = Path(snapshot_download(**config["checkpoint"]))
    vae = Path(hf_hub_download(**config["vae"]))
    with TemporaryDirectory(prefix="varedit-") as directory:
        model_root = Path(directory)
        (model_root / "flan-t5-xl").symlink_to(
            snapshot / "flan-t5-xl", target_is_directory=True
        )
        (model_root / vae.name).symlink_to(vae)
        model = load_model(str(model_root), str(snapshot / "2B-512.pth"), "2B", 512)
        for request in requests:
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            image = generate_image(
                model,
                request["image"],
                request["prompt"],
                seed=request["seed"],
                **config["sampling"],
            )
            image.save(output)


if __name__ == "__main__":
    main()
