"""Generate 16-frame time-lapse videos with the MagicTime RcnzCartoon preset."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from transformers import CLIPTextModel, CLIPTokenizer
from utils.pipeline_magictime import MagicTimePipeline
from utils.unet import UNet3DConditionModel
from utils.util import load_weights, save_videos_grid

CONFIG = Path(__file__).with_name("config.json")
PRESET = Path("/opt/tianyi/magictime/sample_configs/RcnzCartoon.yaml")
BASE = "Base_Model/stable-diffusion-v1-5"
COMPONENTS = [
    f"{BASE}/text_encoder/config.json",
    f"{BASE}/text_encoder/model.safetensors",
    f"{BASE}/tokenizer/*",
    f"{BASE}/unet/config.json",
    f"{BASE}/unet/diffusion_pytorch_model.bin",
    f"{BASE}/vae/config.json",
    f"{BASE}/vae/diffusion_pytorch_model.safetensors",
    "Base_Model/motion_module/motion_module.ckpt",
    "DreamBooth/RcnzCartoon.safetensors",
    "Magic_Weights/magic_adapter_s/magic_adapter_s.ckpt",
    "Magic_Weights/magic_adapter_t/configuration.json",
    "Magic_Weights/magic_adapter_t/default/*",
    "Magic_Weights/magic_text_encoder/configuration.json",
    "Magic_Weights/magic_text_encoder/default/*",
]


def load_model(revision, architecture, device):
    source = Path(
        snapshot_download(
            "BestWishYsh/MagicTime", revision=revision, allow_patterns=COMPONENTS
        )
    )
    base = str(source / BASE)
    tokenizer = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(
        device
    )
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(device)
    unet = UNet3DConditionModel.from_pretrained_2d(
        base,
        subfolder="unet",
        unet_additional_kwargs=OmegaConf.to_container(
            architecture.unet_additional_kwargs
        ),
    ).to(device)
    if device != "cpu":
        unet.enable_xformers_memory_efficient_attention()
    pipeline = MagicTimePipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        unet=unet,
        scheduler=DDIMScheduler(**architecture.noise_scheduler_kwargs),
    ).to(device)
    weights = source / "Magic_Weights"
    return load_weights(
        pipeline,
        motion_module_path=str(source / "Base_Model/motion_module/motion_module.ckpt"),
        dreambooth_model_path=str(source / "DreamBooth/RcnzCartoon.safetensors"),
        magic_adapter_s_path=str(weights / "magic_adapter_s/magic_adapter_s.ckpt"),
        magic_adapter_t_path=str(weights / "magic_adapter_t"),
        magic_text_encoder_path=str(weights / "magic_text_encoder"),
    ).to(device)


def save_video(pipeline, preset, prompt, seed, output):
    torch.manual_seed(seed)
    result = pipeline(
        [prompt],
        negative_prompt=list(preset.n_prompt),
        num_inference_steps=preset.steps,
        guidance_scale=preset.guidance_scale,
        height=preset.H,
        width=preset.W,
        video_length=preset.L,
    )
    save_videos_grid(result.videos, str(output.resolve()))


def main(device="cuda", *, prepare_pipeline=None):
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
    preset, architecture = OmegaConf.load(PRESET)
    settings = json.loads(CONFIG.read_text())
    torch.manual_seed(214)
    pipeline = load_model(settings["revision"], architecture, device)
    if prepare_pipeline is not None:
        pipeline = prepare_pipeline(pipeline)
    for request in requests:
        save_video(
            pipeline,
            preset,
            request["prompt"],
            request["seed"],
            Path(request["output"]),
        )


if __name__ == "__main__":
    main()
