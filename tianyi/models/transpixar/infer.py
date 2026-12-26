"""Generate premultiplied RGB and alpha video with TransPixar."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import CogVideoXDPMScheduler
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download
from pipeline_rgba import CogVideoXPipeline
from rgba_utils import decode_latents, prepare_for_rgba_inference


def load_pipeline(config, *, device=None):
    base = snapshot_download(**config["checkpoint"])
    lora = hf_hub_download(**config["lora"])
    pipe = CogVideoXPipeline.from_pretrained(base, torch_dtype=torch.bfloat16)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    pipe.enable_sequential_cpu_offload(device=device)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    sampling = config["sampling"]
    spatial_stride = pipe.vae_scale_factor_spatial * 2
    temporal_stride = pipe.vae_scale_factor_temporal
    seq_length = (
        2
        * (sampling["height"] // spatial_stride)
        * (sampling["width"] // spatial_stride)
        * ((sampling["num_frames"] - 1) // temporal_stride + 1)
    )
    prepare_for_rgba_inference(
        pipe.transformer,
        rgba_weights_path=lora,
        device=device or "cuda",
        dtype=torch.bfloat16,
        text_length=226,
        seq_length=seq_length,
    )
    return pipe


@torch.no_grad()
def generate(pipe, prompt, generator, sampling):
    latents = pipe(
        prompt=prompt,
        generator=generator,
        output_type="latent",
        use_dynamic_cfg=True,
        **sampling,
    ).frames
    rgb, alpha = latents.chunk(2, dim=1)
    frames = decode_latents(pipe, rgb)
    alpha = np.repeat(
        decode_latents(pipe, alpha).max(axis=-1, keepdims=True), 3, axis=-1
    )
    return frames[0] * alpha[0], alpha[0]


def main(*, device=None, make_generator=torch.manual_seed):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/transpixar.mp4"))
    args = parser.parse_args()

    if args.requests:
        with args.requests.open() as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = (
        load_pipeline(config)
        if device is None
        else load_pipeline(config, device=device)
    )
    for request in requests:
        output = Path(request["output"])
        alpha_path = output.parent / "native_alpha" / output.name
        output.parent.mkdir(parents=True, exist_ok=True)
        alpha_path.parent.mkdir(parents=True, exist_ok=True)
        rgb, alpha = generate(
            pipe, request["prompt"], make_generator(request["seed"]), config["sampling"]
        )
        export_to_video(rgb, str(output), fps=config["fps"])
        export_to_video(alpha, str(alpha_path), fps=config["fps"])


if __name__ == "__main__":
    main()
