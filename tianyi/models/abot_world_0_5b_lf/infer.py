"""Roll out two ABot-World LF blocks from an initial image and a prompt."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

ROOT = Path("/opt/tianyi/abot-world")
CONFIG = Path(__file__).with_name("config.json")
WIDTH, HEIGHT = 1280, 704
FPS = 12


def load_config(source, root):
    config = OmegaConf.merge(
        OmegaConf.load(root / "configs/default_config.yaml"),
        OmegaConf.load(root / "configs/long_forcing_dmd.yaml"),
    )
    config.model_kwargs.model_name = str(source)
    config.text_encoder_kwargs.tokenizer_path = str(source / "google/umt5-xxl")
    config.text_encoder_kwargs.encoder_pth_path = str(
        source / "models_t5_umt5-xxl-enc-bf16.pth"
    )
    config.taew2_2_checkpoint = str(source / "taew2_2.pth")
    config.vae_kwargs.pretrained_path = str(source / "Wan2.2_VAE.pth")
    return config


@torch.no_grad()
def load_pipeline(revision, *, root, device, force_dynamic_swap):
    from pipeline import CausalInferencePipeline
    from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb, gpu
    from utils.misc import set_seed
    from utils.wan_wrapper import create_vae_from_config
    from wan.modules.helios_kernels import (
        replace_all_norms_with_flash_norms,
        replace_rope_with_flash_rope,
    )

    source = Path(
        snapshot_download(
            "acvlab/ABot-World-0-5B-LF",
            revision=revision,
            allow_patterns=[
                "config.json",
                "diffusion_pytorch_model.safetensors",
                "Wan2.2_VAE.pth",
                "taew2_2.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                "google/umt5-xxl/*",
            ],
        )
    )
    set_seed(42)
    config = load_config(source, root)
    pipeline = CausalInferencePipeline(
        config, device=torch.device(device), vae=create_vae_from_config(config)
    )
    replace_all_norms_with_flash_norms(pipeline.generator.model)
    replace_rope_with_flash_rope()
    pipeline.to(dtype=torch.bfloat16)
    if force_dynamic_swap or get_cuda_free_memory_gb(gpu) < 40:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
    else:
        pipeline.text_encoder.to(device=gpu)
    pipeline.generator.to(device=gpu)
    pipeline.vae.to(device=gpu)
    pipeline.encoder.to(device=gpu)
    return pipeline


class FrameCollector:
    def __init__(self):
        self.frames = []

    def append_data(self, frame):
        self.frames.append(frame)


@torch.no_grad()
def rollout(pipeline, prompt, image, seed):
    from utils.misc import set_seed

    set_seed(seed)
    device = pipeline.device
    per_block = pipeline.args.num_frame_per_block
    encoder = pipeline.encoder
    factor = encoder.upsampling_factor
    noise = torch.randn(
        1,
        per_block,
        encoder.z_dim,
        HEIGHT // factor,
        WIDTH // factor,
        device=device,
        dtype=torch.bfloat16,
    )
    # Each request starts a new stream, with decoder state shared by its two blocks.
    pipeline.vae.model.clear_cache()
    pipeline.set_prompts([prompt], device=device)
    pipeline.reset_stream(
        batch_size=1, dtype=torch.bfloat16, device=device, initial_latent=None
    )
    pipeline.set_first_frame_latent(
        str(image), height=HEIGHT, width=WIDTH, device=device
    )

    output = FrameCollector()
    for _ in range(2):
        pipeline.set_act(
            {"W": True}, height=HEIGHT, width=WIDTH, num_frames=per_block, device=device
        )
        latents = pipeline.generate_next_block(noise)
        pipeline.decode_block_and_write(latents, output)
        noise = torch.randn_like(noise)
    if len(output.frames) != 21:
        raise ValueError(f"Expected 21 frames, got {len(output.frames)}")
    return output.frames


def main(*, root=ROOT, device="cuda", force_dynamic_swap=False):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument(
        "--requests", type=Path, help="JSONL with image, prompt, seed and output"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.image is not None and (args.prompt is None or args.output is None):
        parser.error("--image requires --prompt and --output")

    requests = (
        [json.loads(line) for line in args.requests.read_text().splitlines()]
        if args.requests
        else [
            {
                "image": args.image,
                "prompt": args.prompt,
                "seed": args.seed,
                "output": args.output,
            }
        ]
    )
    pipeline = load_pipeline(
        json.loads(CONFIG.read_text())["revision"],
        root=root,
        device=device,
        force_dynamic_swap=force_dynamic_swap,
    )
    for request in requests:
        frames = rollout(pipeline, request["prompt"], request["image"], request["seed"])
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(
            output, frames, fps=FPS, codec="libx264", quality=8, macro_block_size=None
        )


if __name__ == "__main__":
    main()
