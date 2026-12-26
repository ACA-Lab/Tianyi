"""Generate a 49-frame CogVideoX video from Canny control frames."""

import argparse
import json
from pathlib import Path

import torch
from cogvideo_controlnet import CogVideoXControlnet
from cogvideo_transformer import CustomCogVideoXTransformer3DModel
from controlnet_pipeline import ControlnetCogVideoXPipeline
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDDIMScheduler,
    CogVideoXDPMScheduler,
)
from diffusers.utils import export_to_video
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import T5EncoderModel, T5Tokenizer

CONFIG = Path(__file__).with_name("config.json")
FRAME_COUNT = 49
FPS = 8


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(8)
    base = Path(
        snapshot_download(
            **config["base"],
            allow_patterns=[
                "text_encoder/*",
                "transformer/*",
                "vae/*",
                "tokenizer/*",
                "scheduler/*",
            ],
        )
    )
    target = snapshot_download(
        **config["controlnet"],
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    modules = {}
    for name, cls, path in (
        ("text_encoder", T5EncoderModel, base / "text_encoder"),
        ("transformer", CustomCogVideoXTransformer3DModel, base / "transformer"),
        ("vae", AutoencoderKLCogVideoX, base / "vae"),
        ("controlnet", CogVideoXControlnet, target),
    ):
        module, info = cls.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            output_loading_info=True,
        )
        errors = {
            key: info[key]
            for key in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
            if info.get(key)
        }
        if errors:
            raise RuntimeError(f"Checkpoint does not match {name}: {errors}")
        modules[name] = module

    tokenizer = T5Tokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    ddim = CogVideoXDDIMScheduler.from_pretrained(
        base / "scheduler", local_files_only=True
    )
    scheduler = CogVideoXDPMScheduler.from_config(
        ddim.config, timestep_spacing="trailing"
    )
    pipe = ControlnetCogVideoXPipeline(
        tokenizer=tokenizer, scheduler=scheduler, **modules
    )
    pipe.to(device=device, dtype=torch.bfloat16)
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


@torch.inference_mode()
def generate(pipe, controls, prompt, seed, output, sampling):
    frames = []
    for path in sorted(controls.glob("*.png")):
        with Image.open(path) as image:
            frames.append(image.convert("RGB"))
    if len(frames) != FRAME_COUNT:
        raise ValueError(
            f"Expected {FRAME_COUNT} Canny frames in {controls}, got {len(frames)}"
        )
    video = pipe(
        prompt=prompt,
        controlnet_frames=frames,
        num_frames=FRAME_COUNT,
        num_videos_per_prompt=1,
        generator=torch.Generator("cpu").manual_seed(seed),
        **sampling,
    ).frames[0]
    if len(video) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} generated frames, got {len(video)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(video, str(output), fps=FPS)


def main(load=load_pipeline):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-frames", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    pipe = load(config)
    generate(
        pipe,
        args.control_frames,
        args.prompt,
        args.seed,
        args.output,
        config["sampling"],
    )


if __name__ == "__main__":
    main()
