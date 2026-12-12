"""Generate a video with the native LongLive 2.0 BF16 pipeline."""

import argparse
import json
import os
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from pipeline import CausalDiffusionInferencePipeline
from utils.config import normalize_config
from utils.inference_utils import (
    load_generator_checkpoint,
    prepare_single_prompt_inputs,
    save_video,
)

from tianyi.models.modelscope_files import download_files

SOURCE = Path("/opt/tianyi/longlive2")


@torch.no_grad()
def load_pipeline(config, checkpoint, device):
    torch.manual_seed(0)
    pipe = CausalDiffusionInferencePipeline(config, device=device)
    load_generator_checkpoint(pipe.generator, checkpoint)
    pipe.to(device=device, dtype=torch.bfloat16)
    pipe.generator.model.eval().requires_grad_(False)
    return pipe


def generate(pipe, config, prompt, seed, output, device, fps):
    backend = getattr(torch, device.type)
    pipe.generator.to(device=device, dtype=torch.bfloat16)
    pipe.text_encoder.to(device=device)
    backend.empty_cache()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    backend.manual_seed_all(seed)
    noise, prompts = prepare_single_prompt_inputs(config, prompt, device)

    def offload_text(module, inputs, output):
        module.text_encoder.to("cpu")
        backend.empty_cache()

    decode = pipe.vae.decode_to_pixel

    def decode_after_offload(latents):
        # Free the denoiser and attention caches before decoding on the same card.
        pipe.generator.to("cpu")
        pipe.kv_cache_pos = None
        pipe.kv_cache_neg = None
        pipe.crossattn_cache_pos = None
        pipe.crossattn_cache_neg = None
        backend.empty_cache()
        return decode(latents)

    hook = pipe.text_encoder.register_forward_hook(offload_text)
    pipe.vae.decode_to_pixel = decode_after_offload
    try:
        with torch.inference_mode():
            video = pipe.inference(noise=noise, text_prompts=prompts)[0]
    finally:
        hook.remove()
        pipe.vae.decode_to_pixel = decode
    save_video(video, output, fps=fps)
    pipe.vae.model.clear_cache()


def main(*, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path("/outputs/longlive2-5b.mp4")
    )
    args = parser.parse_args()

    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        requests = [{"prompt": args.prompt, "seed": args.seed, "output": args.output}]

    recipe = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**recipe["checkpoint"])
    wan_root = download_files(**recipe["wan"])
    config = normalize_config(OmegaConf.load(SOURCE / "configs/inference.yaml"))
    config.num_output_frames = recipe["latent_frames"]
    config.image_or_video_shape[1] = config.num_output_frames
    device = torch.device(device)
    original_dir = Path.cwd()
    with TemporaryDirectory(prefix="longlive-") as directory:
        work = Path(directory)
        (work / "wan_models").mkdir()
        (work / "wan_models" / config.model_kwargs.model_name).symlink_to(wan_root)
        os.chdir(work)
        try:
            pipe = load_pipeline(config, checkpoint, device)
            for request in requests:
                generate(
                    pipe,
                    config,
                    request["prompt"],
                    request["seed"],
                    original_dir / request["output"],
                    device,
                    recipe["fps"],
                )
        finally:
            os.chdir(original_dir)


if __name__ == "__main__":
    main()
