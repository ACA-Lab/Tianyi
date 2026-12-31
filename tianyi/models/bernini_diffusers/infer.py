"""Generate a single image from text with the original Bernini pipeline."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from bernini.cli import (
    add_common_args,
    build_pipeline,
    generation_kwargs,
    resolve_system_prompt,
)
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    parser = ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args([])
    args.config = snapshot_download(**config["checkpoint"])
    args.task_type = "t2i"
    pipe = build_pipeline(args, torch.device(device))
    defaults = generation_kwargs(args)
    system_prompt = resolve_system_prompt({"task_type": args.task_type}, args)
    return pipe, defaults, system_prompt


def generate_image(pipeline, prompt, *, seed, **sampling):
    pipe, defaults, system_prompt = pipeline
    options = {**defaults, **sampling, "seed": seed}
    with TemporaryDirectory(prefix="bernini-") as directory:
        output = Path(directory) / "image.png"
        pipe(
            "t2i",
            prompt,
            output_path=str(output),
            system_prompt=system_prompt,
            **options,
        )
        with Image.open(output) as image:
            return image.convert("RGB")


def main():
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )


if __name__ == "__main__":
    main()
