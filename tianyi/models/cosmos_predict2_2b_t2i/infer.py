"""Generate images with Cosmos Predict2 2B and its native guardrail."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import Cosmos2TextToImagePipeline
from huggingface_hub import snapshot_download

from tianyi.models.cosmos_predict2_guardrail import load_guardrail
from tianyi.models.text_to_image import generate_image


def build_pipeline(config):
    source = snapshot_download(**config["checkpoint"])
    return Cosmos2TextToImagePipeline.from_pretrained(
        source,
        safety_checker=load_guardrail(),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )


def load_pipeline(config):
    pipe = build_pipeline(config)
    pipe.enable_model_cpu_offload()
    return pipe


def generate_request(pipe, request, sampling, *, record_refusals):
    output = Path(request["output"])
    refusal = output.with_suffix(".refusal.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        image = generate_image(
            pipe, request["prompt"], seed=request["seed"], **sampling
        )
    except ValueError as error:
        if not record_refusals or not str(error).startswith(
            "Cosmos Guardrail detected unsafe text in the prompt:"
        ):
            raise
        output.unlink(missing_ok=True)
        refusal.write_text(str(error) + "\n")
        return

    image.convert("RGB").save(output)
    refusal.unlink(missing_ok=True)


def main(*, load=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.output is None:
            parser.error("--prompt requires --output")
        requests = [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load(config)
    for request in requests:
        generate_request(
            pipe, request, config["sampling"], record_refusals=args.requests is not None
        )


if __name__ == "__main__":
    main()
