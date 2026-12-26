"""Sample Lametta on MetaX C500 and save the FP16 inputs to the CPU decoder."""

import argparse
import json
from pathlib import Path

import torch

from tianyi.models.lametta import infer
from tianyi.models.text_to_image import generate_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(row) for row in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --output")

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    pipe = infer.load_embedded_single_file(
        config, scheduler_class=infer.DDIMScheduler, upcast_vae=False
    )
    pipe.vae.save_pretrained(args.work)
    for index, request in enumerate(requests):
        latent = generate_image(
            pipe,
            request["prompt"],
            seed=request["seed"],
            output_type="latent",
            **config["sampling"],
        )
        # Match the division on C500 just before StableDiffusionPipeline calls decode.
        sample = latent.unsqueeze(0) / pipe.vae.config.scaling_factor
        torch.save((sample.cpu(), request["output"]), args.work / f"{index}.pt")


if __name__ == "__main__":
    main()
