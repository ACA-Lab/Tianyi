"""Generate a 1K text-to-video clip with UltraWan."""

import json
from pathlib import Path

import torch
from diffsynth import ModelManager, WanVideoPipeline, save_video
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.video_diffusion import read_requests

WAN_WEIGHTS = (
    "diffusion_pytorch_model.safetensors",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "Wan2.1_VAE.pth",
)


def load_pipeline(config):
    base = Path(
        snapshot_download(
            **config["base"], allow_patterns=[*WAN_WEIGHTS, "google/umt5-xxl/*"]
        )
    )
    adapter = hf_hub_download(**config["adapter"])
    manager = ModelManager(device="cpu")
    manager.load_models(
        [str(base / name) for name in WAN_WEIGHTS], torch_dtype=torch.bfloat16
    )
    manager.load_lora(adapter, lora_alpha=config["lora_alpha"])
    pipe = WanVideoPipeline.from_model_manager(
        manager, torch_dtype=torch.bfloat16, device="cuda"
    )
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    return pipe


def main():
    requests = read_requests(__doc__)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config)
    for row in requests:
        frames = pipe(prompt=row["prompt"], seed=row["seed"], **config["sampling"])
        output = Path(row["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_video(frames, str(output), fps=config["fps"], quality=8)


if __name__ == "__main__":
    main()
