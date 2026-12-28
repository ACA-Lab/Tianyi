"""Generate native turntable views with Shap-E."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import ShapEPipeline

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(checkpoint, device="cuda"):
    torch.set_num_threads(4)
    return ShapEPipeline.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        torch_dtype=torch.float16,
        use_safetensors=False,
    ).to(device)


@torch.inference_mode()
def generate(
    pipe, condition, seed, output, sampling, device="cuda", *, initial_noise=None
):
    if initial_noise is None:
        noise = {"generator": torch.Generator(device).manual_seed(seed)}
    else:
        noise = {"latents": initial_noise(seed, device)}
    frames = pipe(
        condition,
        **noise,
        output_type="pil",
        **sampling,
    ).images[0]
    output.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        frame.save(output / f"frame_{index:02d}.png")


def main(device="cuda", *, initial_noise=None):
    config = json.loads(CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=config["seed"])
    parser.add_argument("--output", type=Path, default=Path("/outputs/shap_e"))
    args = parser.parse_args()
    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"prompt": args.prompt, "seed": args.seed, "output": str(args.output)}]
    )
    pipe = load_pipeline(config["checkpoint"], device)
    for request in requests:
        generate(
            pipe,
            request["prompt"],
            request["seed"],
            Path(request["output"]),
            config["sampling"],
            device=device,
            initial_noise=initial_noise,
        )


if __name__ == "__main__":
    main()
