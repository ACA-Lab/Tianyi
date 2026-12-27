"""Generate videos with CineScale's Wan 2.1 1.3B sampler."""

import argparse
import json
from pathlib import Path

import torch
from diffsynth import ModelManager, WanVideoPipeline, save_video
from huggingface_hub import hf_hub_download, snapshot_download


def load_pipeline(config, *, device="cuda"):
    components = config["components"]
    base = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=[*components, "google/umt5-xxl/*"]
        )
    )
    lora = hf_hub_download(**config["lora"])
    manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    manager.load_models(
        [str(base / filename) for filename in components], torch_dtype=torch.bfloat16
    )
    manager.load_lora(lora, lora_alpha=config["lora_alpha"])
    pipeline = WanVideoPipeline.from_model_manager(
        manager, torch_dtype=torch.bfloat16, device=device
    )
    pipeline.enable_vram_management(num_persistent_param_in_dit=None)
    pipeline.dit.set_ntk(config["ntk"])
    return pipeline


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/cinescale.mp4"))
    args = parser.parse_args()
    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipeline = load_pipeline(config, device=device)
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            frames = pipeline(
                prompt=request["prompt"], seed=request["seed"], **config["sampling"]
            )
        save_video(frames, str(output), fps=config["fps"])


if __name__ == "__main__":
    main()
