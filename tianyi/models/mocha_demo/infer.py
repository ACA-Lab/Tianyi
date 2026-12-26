"""Generate video from speech and text with the MoCha demo."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from diffusers import (
    AutoencoderKLHunyuanVideo,
    FlowMatchEulerDiscreteScheduler,
    HunyuanVideoPipeline,
)
from embed_audio import Wav2VecEmbedder
from huggingface_hub import hf_hub_download, snapshot_download
from pipeline_hunyuan_video_mocha import HunyuanVideoMoChaPipeline
from transformer_hunyuan_video_mocha import HunyuanVideoTransformer3DModelMoCha

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, "
    "images, overall gray, worst quality, low quality, weak dynamics, erratic motions, JPEG "
    "compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn "
    "faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background."
)


def download_base():
    return snapshot_download(
        "hunyuanvideo-community/HunyuanVideo",
        revision="e8c2aaa66fe3742a32c11a6766aecbf07c56e773",
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "text_encoder/*",
            "text_encoder_2/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "transformer/*",
            "vae/*",
        ],
    )


def download_checkpoint():
    return hf_hub_download(
        "CongWei1230/MoCha-Demo",
        "model.ckpt",
        revision="35850518267d7ab5ed5de5b84b8c61fee2c44191",
    )


@torch.no_grad()
def load_pipeline():
    base = download_base()
    checkpoint = download_checkpoint()
    text = HunyuanVideoPipeline.from_pretrained(
        base, transformer=None, vae=None, local_files_only=True
    )
    for encoder in (text.text_encoder, text.text_encoder_2):
        encoder.eval().to(device="cuda:0", dtype=torch.bfloat16)

    vae = AutoencoderKLHunyuanVideo.from_pretrained(
        base, subfolder="vae", low_cpu_mem_usage=False, local_files_only=True
    ).eval()
    vae.enable_tiling()
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        base, subfolder="scheduler", local_files_only=True
    )
    transformer = HunyuanVideoTransformer3DModelMoCha.from_pretrained(
        base, subfolder="transformer", low_cpu_mem_usage=False, local_files_only=True
    )
    transformer._init_s2v_layers()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {key.removeprefix("transformer."): value for key, value in state.items()}
    for name, param in transformer.named_parameters():
        param.copy_(state.pop(name))
    transformer.eval().to(device="cuda:1", dtype=torch.bfloat16)
    return HunyuanVideoMoChaPipeline(
        transformer=transformer, vae=vae, scheduler=scheduler, txt_encoder=text
    )


def load_embedder(device="cuda:0"):
    folder = "wav2vec2-base-960h"
    base = snapshot_download(
        "FrancisRing/StableAvatar",
        revision="181c0c25d761e0bfa00290cc06f5f769b7feba2c",
        allow_patterns=[f"{folder}/*.json", f"{folder}/model.safetensors"],
    )
    return Wav2VecEmbedder(str(Path(base) / folder), device=device)


@torch.inference_mode()
def generate(pipeline, embedder, request):
    audio = embedder.embed(audio_path=str(request["audio"]))
    count = (min(len(audio), 129) - 1) // 4 * 4 + 1
    noise = request.get("initial_noise")
    latents = (
        torch.load(noise, map_location="cpu", weights_only=True) if noise else None
    )
    pipeline.transformer.to("cuda:1")
    latents = pipeline(
        prompts=[request["prompt"]],
        negative_prompt=NEGATIVE_PROMPT,
        audio_embeds=[audio[:count]],
        height=480,
        width=832,
        num_frames=count,
        num_inference_steps=50,
        generator=torch.Generator(device="cuda:1").manual_seed(request["seed"]),
        latents=latents,
        guidance_scale=7.0,
        audio_guidance_scale=2.0,
        timestep_shift=7.0,
        task="st2v",
        output_type="latent",
    ).frames
    # The transformer and VAE each fit on the second A100 on their own.
    pipeline.transformer.to("cpu")
    torch.cuda.empty_cache()
    vae = pipeline.vae.to(device="cuda:1", dtype=torch.bfloat16)
    decoded = vae.decode(
        latents.to(device="cuda:1", dtype=vae.dtype) / vae.config.scaling_factor,
        return_dict=False,
    )[0]
    frames = pipeline.video_processor.postprocess_video(decoded, output_type="np")[0]
    del decoded
    vae.to("cpu")
    torch.cuda.empty_cache()
    return np.clip(frames * 255, 0, 255).astype(np.uint8)


def write_video(frames, audio, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "832x480",
            "-r",
            "24",
            "-i",
            "-",
            "-i",
            str(audio),
            "-t",
            f"{len(frames) / 24:.6f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(output),
        ],
        input=np.ascontiguousarray(frames).tobytes(),
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--requests", type=Path)
    group.add_argument("--prompt")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--initial-noise", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.audio and args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --audio and --output")
    pipeline = load_pipeline()
    embedder = load_embedder()
    for request in requests:
        write_video(
            generate(pipeline, embedder, request), request["audio"], request["output"]
        )


if __name__ == "__main__":
    main()
