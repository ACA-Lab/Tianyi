"""Generate a 96-frame video with the Lumina-Video f24R960 checkpoint."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from generate import CANDIDATE_SAMPLE_CONFIGS, VideoSampler, set_sequence_parallel
from huggingface_hub import snapshot_download

CONFIG = Path(__file__).with_name("config.json")


def load_model(config, *, vae_device="cuda:1"):
    checkpoint = snapshot_download(
        "Alpha-VLLM/Lumina-Video-f24R960",
        revision=config["revision"],
        allow_patterns=["model_args.pth", "consolidated.00-of-01.pth"],
    )
    args = argparse.Namespace(ckpt=checkpoint, precision="bf16", hf_token=None)
    model = VideoSampler(
        args,
        gemma_revision=config["gemma_revision"],
        vae_revision=config["vae_revision"],
        vae_device=vae_device,
    )
    model.vae.enable_tiling(
        tile_sample_min_height=256,
        tile_sample_min_width=256,
        tile_overlap_factor_height=0.25,
        tile_overlap_factor_width=0.25,
    )
    model.vae.enable_slicing()
    return model


def save_video(model, prompt, seed, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        model.sample_one_config(
            "1248x704",
            24,
            96,
            prompt,
            "",
            CANDIDATE_SAMPLE_CONFIGS["f24F96R960"],
            work,
            seed=seed,
        )
        next(Path(work).glob("*.mp4")).replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prompt is not None and args.output is None:
        parser.error("--prompt requires --output")

    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]
    )
    torch.cuda.set_device(0)
    with TemporaryDirectory() as work:
        rendezvous = (Path(work) / "nccl").as_uri()
        dist.init_process_group("nccl", init_method=rendezvous, rank=0, world_size=1)
        try:
            set_sequence_parallel(1)
            model = load_model(json.loads(CONFIG.read_text()))
            for request in requests:
                save_video(
                    model, request["prompt"], request["seed"], Path(request["output"])
                )
        finally:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
