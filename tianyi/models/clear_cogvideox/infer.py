"""Remove burned-in subtitles from a 49-frame video with CLEAR CogVideoX-2b."""

import argparse
import subprocess
from pathlib import Path

import inference_cogvideox_clear as clear
import torch
from diffusers import (
    AutoencoderKLCogVideoX,
    CogVideoXDPMScheduler,
    CogVideoXTransformer3DModel,
)
from huggingface_hub import hf_hub_download, snapshot_download
from peft import LoraConfig
from PIL import Image
from transformers import AutoTokenizer, T5EncoderModel

PROMPT = "Please remove the subtitle text from the video while preserving the original content."


@torch.no_grad()
def load_model(device="cuda"):
    base = snapshot_download(
        "zai-org/CogVideoX-2b",
        revision="1137dacfc2c9c012bed6a0793f4ecf2ca8e7ba01",
        allow_patterns=[
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "transformer/*",
            "vae/*",
        ],
    )
    adapter = hf_hub_download(
        "charlesw09/CLEAR-mask-free-video-subtitle-removal-CogvideoX",
        filename="cogvideox_2b_CLEAR_lora_checkpoint.pt",
        revision="95f38e7d6014fe1e64c1dd7f57c0fc2d0bebee3a",
    )
    dtype = torch.float16
    tokenizer = AutoTokenizer.from_pretrained(base, subfolder="tokenizer")
    encoder = T5EncoderModel.from_pretrained(
        base, subfolder="text_encoder", torch_dtype=dtype
    ).to(device)
    prompt = clear.encode_prompt(tokenizer, encoder, PROMPT, device, dtype)
    del encoder
    transformer = CogVideoXTransformer3DModel.from_pretrained(
        base, subfolder="transformer", torch_dtype=dtype
    )
    clear.expand_transformer_input_channels(transformer)
    transformer.add_adapter(
        LoraConfig(
            r=64,
            lora_alpha=64,
            init_lora_weights=True,
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    clear.load_checkpoint(transformer, adapter)
    transformer.eval().to(device, dtype=dtype)
    vae = AutoencoderKLCogVideoX.from_pretrained(
        base, subfolder="vae", torch_dtype=dtype
    ).to(device)
    vae.enable_slicing()
    vae.enable_tiling()
    scheduler = CogVideoXDPMScheduler.from_pretrained(base, subfolder="scheduler")
    return vae, transformer, scheduler, prompt


@torch.no_grad()
def remove_subtitles(model, video, seed, device="cuda"):
    vae, transformer, scheduler, prompt = model
    frames, _, count, _, _ = clear.load_video_frames(str(video), height=480, width=720)
    if count != 49:
        raise ValueError(f"CLEAR expects one 49-frame clip, received {count} frames")
    torch.manual_seed(seed)
    torch.get_device_module(device).manual_seed_all(seed)
    inputs = frames.unsqueeze(0).permute(0, 2, 1, 3, 4).to(device, dtype=torch.float16)
    latent = vae.encode(inputs).latent_dist.sample() * vae.config.scaling_factor
    del inputs, frames
    latent = clear.denoise_chunk(
        transformer,
        scheduler,
        latent.permute(0, 2, 1, 3, 4),
        prompt,
        50,
        seed,
        device,
        torch.float16,
    )
    decoded = vae.decode(
        latent.permute(0, 2, 1, 3, 4) / vae.config.scaling_factor
    ).sample
    frames = decoded[0].permute(1, 2, 3, 0)[:49].cpu().float()
    return (((frames + 1) / 2).clamp(0, 1) * 255).byte().numpy()


def save_output(frames, output):
    folder = output.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    for index, rgb in enumerate(frames):
        Image.fromarray(rgb).save(folder / f"{index:05d}.png")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "24",
            "-i",
            folder / "%05d.png",
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = load_model(device)
    save_output(remove_subtitles(model, args.video, args.seed, device), args.output)


if __name__ == "__main__":
    main()
