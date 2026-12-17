"""Generate a new scene from a subject reference with OminiControl subject_512."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import FluxPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from omini.pipeline.flux_omini import Condition, generate
from PIL import Image

BASE = "black-forest-labs/FLUX.1-dev"
BASE_REVISION = "7a2a78fe44f3a51c8ab95f1b6de4de8148def560"


def load_pipeline(*, device="cuda:0"):
    base = snapshot_download(
        BASE,
        revision=BASE_REVISION,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "text_encoder_2/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "transformer/*",
            "vae/*",
        ],
    )
    adapter = Path(
        hf_hub_download(
            "Yuanshi/OminiControl",
            "omini/subject_512.safetensors",
            revision="f482fe8e333f8ce325e1300613f72a042b1a7d9b",
        )
    )
    pipe = FluxPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="subject"
    )
    pipe.set_adapters(["subject"], adapter_weights=[1.0])
    return pipe.to(device)


@torch.inference_mode()
def infer(pipe, image, prompt, seed, output, *, device="cuda:0"):
    with Image.open(image) as source:
        reference = source.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    torch.manual_seed(seed)
    torch.get_device_module(torch.device(device)).manual_seed_all(seed)
    result = generate(
        pipe,
        prompt=prompt,
        conditions=[Condition(reference, "subject", position_delta=(0, 32))],
        generator=torch.Generator(device=device).manual_seed(seed),
        num_inference_steps=24,
        height=512,
        width=512,
        guidance_scale=3.5,
        image_guidance_scale=1.5,
    ).images[0]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output)


def read_requests():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = json.loads(args.requests.read_text())
    else:
        if args.prompt is None or args.output is None:
            parser.error("--image requires --prompt and --output")
        requests = [
            dict(
                image=args.image, prompt=args.prompt, seed=args.seed, output=args.output
            )
        ]

    return requests


def main():
    requests = read_requests()
    torch.set_num_threads(4)
    pipe = load_pipeline()
    for request in requests:
        infer(pipe, **request)


if __name__ == "__main__":
    main()
