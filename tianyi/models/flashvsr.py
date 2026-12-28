"""Shared one-step FlashVSR Tiny restoration used by v1 and v1.1."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from infer_flashvsr_tiny import prepare_input_tensor, save_video, tensor2video
from utils.TCDecoder import build_tcdecoder

EXAMPLES = Path("/opt/tianyi/flashvsr/examples/WanVSR")


def load_pipeline(path, device):
    from diffsynth import FlashVSRTinyPipeline, ModelManager

    manager = ModelManager(torch_dtype=torch.bfloat16, device="cpu")
    manager.load_models([str(path)])
    return FlashVSRTinyPipeline.from_model_manager(manager, device=device)


def load(
    config_path, projector, *, device="cuda", pipeline=load_pipeline, manage_memory=True
):
    config = json.loads(config_path.read_text())
    dit = "diffusion_pytorch_model_streaming_dmd.safetensors"
    weights = Path(
        snapshot_download(
            config["repo_id"],
            revision=config["revision"],
            allow_patterns=[dit, "LQ_proj_in.ckpt", "TCDecoder.ckpt"],
        )
    )
    pipe = pipeline(weights / dit, device)
    projection = projector(in_dim=3, out_dim=1536, layer_num=1).to(
        device, dtype=torch.bfloat16
    )
    projection.load_state_dict(
        torch.load(weights / "LQ_proj_in.ckpt", map_location="cpu")
    )
    pipe.denoising_model().LQ_proj_in = projection
    pipe.TCDecoder = build_tcdecoder(
        new_channels=[512, 256, 128, 128], new_latent_channels=784, device=device
    )
    pipe.TCDecoder.load_state_dict(
        torch.load(weights / "TCDecoder.ckpt", map_location="cpu"), strict=False
    )
    pipe.to(device)
    if manage_memory:
        pipe.enable_vram_management(num_persistent_param_in_dit=None)
    context = torch.load(EXAMPLES / "prompt_tensor/posi_prompt.pth", map_location="cpu")
    pipe.init_cross_kv(context_tensor=context)
    pipe.load_models_to_device(["dit", "vae"])
    return pipe


@torch.inference_mode()
def restore(pipe, source, output, *, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.get_device_module(pipe.device).manual_seed_all(seed)
    low, height, width, count, fps = prepare_input_tensor(
        str(source), scale=4, dtype=torch.bfloat16, device=pipe.device
    )
    video = pipe(
        prompt="",
        negative_prompt="",
        cfg_scale=1.0,
        num_inference_steps=1,
        seed=seed,
        LQ_video=low,
        num_frames=count,
        height=height,
        width=width,
        is_full_block=False,
        if_buffer=True,
        topk_ratio=2 * 768 * 1280 / (height * width),
        kv_ratio=3.0,
        local_range=11,
        color_fix=True,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_video(tensor2video(video), str(output.resolve()), fps=fps, quality=6)


def main(load_model):
    parser = argparse.ArgumentParser(
        description="Restore a video or directory of frames with FlashVSR Tiny."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Output MP4")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    restore(load_model(), args.input, args.output, seed=args.seed)
