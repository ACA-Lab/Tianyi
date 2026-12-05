"""Generate an orbit-left video from one image with DimensionX."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.utils import export_to_video, load_image
from huggingface_hub import hf_hub_download, snapshot_download

CONFIG = Path(__file__).with_name("config.json")


def load_pipeline(config):
    checkpoint = snapshot_download(**config["checkpoint"])
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.load_lora_weights(
        str(adapter.parent), weight_name=adapter.name, adapter_name="orbit_left"
    )
    pipe.fuse_lora(lora_scale=config["lora_scale"])
    pipe.to("cuda")
    pipe.enable_model_cpu_offload()
    return pipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    config = json.loads(CONFIG.read_text())
    pipe = load_pipeline(config)
    with torch.inference_mode():
        frames = pipe(
            load_image(args.image),
            args.prompt,
            use_dynamic_cfg=True,
            num_frames=args.num_frames,
            num_inference_steps=args.steps,
        ).frames[0]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(args.output), fps=config["fps"])


if __name__ == "__main__":
    main()
