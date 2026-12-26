"""Generate videos with the CausVid autoregressive sampler."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from causvid.models.wan.causal_inference import InferencePipeline
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf

SOURCE = Path("/opt/tianyi/causvid")


def generate(pipeline, sampling, prompt, seed, output, device="cuda"):
    torch.manual_seed(seed)
    noise = torch.randn(sampling["noise_shape"], device=device, dtype=torch.bfloat16)
    video = pipeline.inference(noise=noise, text_prompts=[prompt])
    frames = video[0].permute(0, 2, 3, 1).cpu().numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(output), fps=sampling["fps"])


def generate_requests(recipe, requests, device="cuda"):
    checkpoint = hf_hub_download(**recipe["checkpoint"])
    wan = Path(snapshot_download(**recipe["wan"])).resolve()
    sampling = recipe["sampling"]
    config = OmegaConf.load(SOURCE / sampling["author_config"])

    # The author loaders resolve the Wan weights relative to the working directory.
    cwd = Path.cwd()
    with TemporaryDirectory(prefix="causvid-") as directory:
        work = Path(directory)
        (work / "wan_models").mkdir()
        (work / "wan_models/Wan2.1-T2V-1.3B").symlink_to(wan, target_is_directory=True)
        os.chdir(work)
        try:
            pipeline = InferencePipeline(config, device=device)
            pipeline.to(device=device, dtype=torch.bfloat16)
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)[
                "generator"
            ]
            pipeline.generator.load_state_dict(state, strict=True)
            del state
            if torch.device(device).type == "mlu":
                pipeline.eval()
        finally:
            os.chdir(cwd)
        for request in requests:
            generate(
                pipeline,
                sampling,
                request["prompt"],
                request["seed"],
                Path(request["output"]),
                device,
            )


@torch.no_grad()
def main(device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/causvid.mp4"))
    args = parser.parse_args()
    recipe = json.loads(Path(__file__).with_name("config.json").read_text())

    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            generate_requests(recipe, (json.loads(line) for line in file), device)
    else:
        generate_requests(
            recipe,
            [{"prompt": args.prompt, "seed": args.seed, "output": args.output}],
            device,
        )


if __name__ == "__main__":
    main()
