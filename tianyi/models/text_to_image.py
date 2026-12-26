"""Run single-image or JSONL batch requests on a Diffusers text-to-image pipeline."""

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download


def download_component(repo, folder, filenames):
    for filename in filenames:
        path = hf_hub_download(**repo, subfolder=folder, filename=filename)
    return Path(path).parent


def generate_image(pipe, prompt, *, seed, generator_device="cuda", **sampling):
    import torch

    with torch.inference_mode():
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        return pipe(prompt=prompt, generator=generator, **sampling).images[0]


def read_requests(description, *, allow_negative_prompt=False):
    parser = argparse.ArgumentParser(description=description)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="Generate a single image from this prompt.")
    source.add_argument(
        "--requests",
        type=Path,
        help="JSONL file with one prompt, seed and output path per line.",
    )
    parser.add_argument(
        "--seed", type=int, help="Seed for a single image (default 42)."
    )
    parser.add_argument("--output", type=Path, help="Output path for a single image.")
    parser.set_defaults(negative_prompt=None)
    if allow_negative_prompt:
        parser.add_argument(
            "--negative-prompt", help="Override the configured negative prompt."
        )
    args = parser.parse_args()

    if args.requests is None:
        if args.output is None:
            parser.error("--prompt requires --output")
        seed = 42 if args.seed is None else args.seed
        requests = [{"prompt": args.prompt, "seed": seed, "output": args.output}]
    else:
        if args.seed is not None or args.output is not None:
            parser.error(
                "Set seed and output in each JSONL record when using --requests"
            )
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
        if not requests:
            parser.error("--requests must contain at least one record")

    return requests, args.negative_prompt


def run_cli(
    load_pipeline,
    config_path,
    description,
    *,
    generate=generate_image,
    request_inputs=None,
    allow_negative_prompt=False,
):
    requests, negative_prompt = read_requests(
        description, allow_negative_prompt=allow_negative_prompt
    )
    config = json.loads(config_path.read_text())
    sampling = config["sampling"]
    if negative_prompt is not None:
        sampling["negative_prompt"] = negative_prompt
    pipe = load_pipeline(config)
    for request in requests:
        prompt = config.get("prompt_prefix", "") + request["prompt"]
        inputs = request_inputs(request) if request_inputs else {}
        image = generate(pipe, prompt, seed=request["seed"], **sampling, **inputs)
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)
