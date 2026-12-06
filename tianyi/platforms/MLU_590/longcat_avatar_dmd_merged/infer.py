"""Animate a portrait with LongCat Avatar 1.5 DMD on four MLU590 cards."""

import math
import os
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import librosa
import numpy as np
import torch
import torch.distributed as dist
import torch_mlu  # noqa: F401
from accelerate import cpu_offload
from audio_separator.separator import Separator
from diffusers.utils import load_image
from longcat_video.audio_process import get_audio_encoder, get_audio_feature_extractor
from longcat_video.audio_process.torch_utils import save_video_ffmpeg
from longcat_video.context_parallel import context_parallel_util as parallel
from longcat_video.modules.autoencoder_kl_wan import AutoencoderKLWan
from longcat_video.modules.avatar.longcat_video_dit_avatar import (
    LongCatVideoAvatarTransformer3DModel,
)
from longcat_video.modules.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from longcat_video.pipeline_longcat_video_avatar import LongCatVideoAvatarPipeline
from transformers import AutoTokenizer, UMT5EncoderModel

from tianyi.models.video_diffusion import read_requests

from .weights import prepare_weights

FRAMES = 93
FPS = 25
CARDS = 4
NEGATIVE_PROMPT = (
    "Close-up, Bright tones, overexposed, static, blurred details, subtitles, style, works, "
    "paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, "
    "ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, "
    "misshapen limbs, fused fingers, still picture, messy background, three legs, many people in "
    "the background, walking backwards"
)
AUDIO_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def load_pipeline(weights, device):
    base = weights / "LongCat-Video"
    avatar = weights / "LongCat-Video-Avatar-1.5"
    options = {"torch_dtype": torch.bfloat16, "local_files_only": True}
    whisper = str(avatar / "whisper-large-v3")
    pipe = LongCatVideoAvatarPipeline(
        tokenizer=AutoTokenizer.from_pretrained(base, subfolder="tokenizer", **options),
        text_encoder=UMT5EncoderModel.from_pretrained(
            base, subfolder="text_encoder", **options
        ),
        vae=AutoencoderKLWan.from_pretrained(base, subfolder="vae", **options),
        scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(
            avatar, subfolder="scheduler", **options
        ),
        dit=LongCatVideoAvatarTransformer3DModel.from_pretrained(
            avatar,
            subfolder="base_model",
            cp_split_hw=parallel.get_optimal_split(CARDS),
            **options,
        ),
        audio_encoder=get_audio_encoder(whisper, "avatar-v1.5").to(device),
        audio_feature_extractor=get_audio_feature_extractor(whisper, "avatar-v1.5"),
        model_type="avatar-v1.5",
    )
    pipe.device = device
    cpu_offload(pipe.dit, execution_device=device)
    return pipe


def audio_condition(pipe, request, device, separator, directory):
    dimensions = torch.zeros(4, dtype=torch.int64, device=device)
    if separator is not None:
        [vocals] = separator.separate(str(request["audio"]))
        vocals = directory / vocals
        speech, sample_rate = librosa.load(vocals, sr=16000)
        vocals.unlink()
        padding = math.ceil((FRAMES / FPS - len(speech) / sample_rate) * sample_rate)
        if padding > 0:
            speech = np.append(speech, [0.0] * padding)
        features = pipe.get_audio_embedding(
            speech,
            fps=FPS,
            device=device,
            sample_rate=sample_rate,
            model_type="avatar-v1.5",
        ).contiguous()
        dimensions[:] = torch.tensor(
            (*features.shape, AUDIO_DTYPES.index(features.dtype)),
            dtype=torch.int64,
            device=device,
        )
    parallel.cp_broadcast(dimensions)
    if separator is None:
        frames, layers, channels, dtype = dimensions.tolist()
        features = torch.zeros(
            (frames, layers, channels), dtype=AUDIO_DTYPES[dtype], device=device
        )
    parallel.cp_broadcast(features)
    indices = torch.arange(FRAMES)[:, None] + torch.arange(-2, 3)[None, :]
    return features[indices.clamp(0, features.shape[0] - 1)][None].to(device)


def generate(requests, weights, rank):
    device = torch.device("mlu", rank)
    torch.mlu.set_device(device)
    timeout = timedelta(hours=24)
    dist.init_process_group(backend="cncl", timeout=timeout)
    parallel.init_context_parallel(CARDS, rank, CARDS)
    group = parallel.get_cp_group()
    dist.distributed_c10d._set_pg_timeout(timeout, group)
    try:
        pipe = load_pipeline(weights, device)
        with TemporaryDirectory(prefix="longcat-avatar-") as scratch:
            scratch = Path(scratch)
            separator = None
            if rank == 0:
                avatar = weights / "LongCat-Video-Avatar-1.5"
                separator = Separator(
                    output_dir=str(scratch),
                    output_single_stem="vocals",
                    model_file_dir=str(avatar / "vocal_separator"),
                )
                separator.torch_device = torch.device("cpu")
                separator.onnx_execution_provider = ["CPUExecutionProvider"]
                separator.load_model("Kim_Vocal_2.onnx")

            for request in requests:
                condition = audio_condition(pipe, request, device, separator, scratch)
                generator = torch.Generator(device=device).manual_seed(
                    request["seed"] + rank
                )
                video, latent = pipe.generate_ai2v(
                    image=load_image(str(request["image"])),
                    prompt=request["prompt"],
                    negative_prompt=NEGATIVE_PROMPT,
                    resolution="480p",
                    num_frames=FRAMES,
                    num_inference_steps=8,
                    text_guidance_scale=1.0,
                    audio_guidance_scale=1.0,
                    output_type="both",
                    generator=generator,
                    audio_emb=condition,
                    use_distill=True,
                )
                if rank == 0:
                    output = Path(request["output"])
                    frames = torch.from_numpy((video[0] * 255).astype(np.uint8))
                    save_video_ffmpeg(
                        frames,
                        str(output.with_suffix("")),
                        str(request["audio"]),
                        fps=FPS,
                        quality=5,
                    )
                del video, latent
                torch.mlu.empty_cache()
                torch.mlu.ipc_collect()
                dist.barrier(group=group)
    finally:
        dist.destroy_process_group()


def main():
    requests = read_requests(__doc__, image_conditioned=True, audio_conditioned=True)
    if any(Path(request["output"]).suffix != ".mp4" for request in requests):
        raise ValueError("LongCat Avatar writes .mp4 outputs")
    rank = int(os.environ["LOCAL_RANK"])
    if int(os.environ["WORLD_SIZE"]) != CARDS or torch.mlu.device_count() != CARDS:
        raise RuntimeError("LongCat Avatar requires four local MLU devices")
    generate(requests, prepare_weights(), rank)


if __name__ == "__main__":
    main()
