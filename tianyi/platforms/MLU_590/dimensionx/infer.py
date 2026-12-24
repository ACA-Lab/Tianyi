"""Generate an orbit-left video from one image with DimensionX."""

import argparse
import json
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from diffusers import CogVideoXImageToVideoPipeline
from diffusers.models.autoencoders import vae
from diffusers.models.embeddings import CogVideoXPatchEmbed, get_3d_rotary_pos_embed
from diffusers.pipelines.cogvideo import pipeline_cogvideox_image2video as cogvideo
from diffusers.utils import export_to_video, load_image
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.platforms.MLU_590.cuda_numpy_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).with_name("config.json")

position_embedding = CogVideoXPatchEmbed._get_positional_embeddings


def positions(self, sample_height, sample_width, sample_frames, device=None):
    table = position_embedding(
        self, sample_height, sample_width, sample_frames, device="cpu"
    )
    return table.to(device)


def rotary(*args, device=None, **kwargs):
    cos, sin = get_3d_rotary_pos_embed(*args, device="cpu", **kwargs)
    return cos.to(device), sin.to(device)


def draw(shape, generator=None, device=None, dtype=None, layout=None, *, seed, counter):
    values = normal_noise(seed, counter, int(np.prod(shape)))
    return torch.from_numpy(values).reshape(shape).to(dtype=dtype, device=device)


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
    pipe.to("mlu")
    pipe.enable_model_cpu_offload(device="mlu")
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
    set_precision()
    torch.mlu.set_device(0)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.mlu.manual_seed_all(args.seed)
    torch.set_num_threads(8)
    config = json.loads(CONFIG.read_text())
    # Build the two position tables on CPU to preserve their FP64 intermediates.
    CogVideoXPatchEmbed._get_positional_embeddings = positions
    cogvideo.get_3d_rotary_pos_embed = rotary
    pipe = load_pipeline(config)

    # Encoding one 720 × 480 image consumes the first Philox block per thread.
    vae.randn_tensor = partial(draw, seed=args.seed, counter=0)
    cogvideo.randn_tensor = partial(draw, seed=args.seed, counter=1)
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
