"""Run one or more image-edit requests with a model-specific loader and edit function."""

import argparse
import json
from pathlib import Path


def read_requests(
    description,
    *,
    image_count=None,
    prompt_required=True,
    source_description_required=False,
):
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=Path, nargs=image_count)
    group.add_argument(
        "--requests",
        type=Path,
        help="JSONL records with image, prompt, seed and output.",
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    if source_description_required:
        parser.add_argument("--source-description")
    args = parser.parse_args()
    if args.image is not None:
        if not args.output or (prompt_required and not args.prompt):
            required = "--prompt and --output" if prompt_required else "--output"
            parser.error(f"--image requires {required}")
        requests = [vars(args)]
    else:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    if source_description_required and any(
        not row.get("source_description") for row in requests
    ):
        parser.error("each request requires a source image description")
    return requests


def run_cli(
    load_pipeline,
    edit,
    config_path,
    description,
    *,
    image_count=None,
    prompt_required=True,
):
    requests = read_requests(
        description, image_count=image_count, prompt_required=prompt_required
    )
    config = json.loads(config_path.read_text())
    pipe = load_pipeline(config)
    for request in requests:
        edit(pipe, request, config["sampling"])
