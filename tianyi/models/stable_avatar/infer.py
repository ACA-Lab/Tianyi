"""Animate a reference image from a text prompt and speech audio."""

import argparse
import json
from io import BytesIO
from pathlib import Path

import librosa
import soundfile
import torch
import wan
from diffusers import FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from torch.hub import download_url_to_file, get_dir
from transformers import AutoTokenizer, Wav2Vec2Model, Wav2Vec2Processor
from wan.models.wan_fantasy_transformer3d_1B import WanTransformer3DFantasyModel
from wan.models.wan_image_encoder import CLIPModel
from wan.models.wan_text_encoder import WanT5EncoderModel
from wan.models.wan_vae import AutoencoderKLWan
from wan.pipeline.wan_inference_long_pipeline import WanI2VTalkingInferenceLongPipeline
from wan.utils.fp8_optimization import replace_parameters_by_name
from wan.utils.utils import filter_kwargs, get_image_to_video_latent

from tianyi.models.video_diffusion import parse_video_requests, write_rounded_video


def load_pipeline(checkpoint, config, *, low_cpu_mem_usage=True):
    base = checkpoint / "Wan2.1-Fun-V1.1-1.3B-InP"
    text = config["text_encoder_kwargs"]
    vae = config["vae_kwargs"]
    dit = config["transformer_additional_kwargs"]
    wav2vec = checkpoint / "wav2vec2-base-960h"
    transformer = WanTransformer3DFantasyModel.from_pretrained(
        str(base / dit["transformer_subpath"]),
        transformer_additional_kwargs=dit,
        low_cpu_mem_usage=False,
        torch_dtype=torch.bfloat16,
    )
    state = torch.load(
        checkpoint / "StableAvatar-1.3B/transformer3d-square.pt", map_location="cpu"
    )
    transformer.load_state_dict(state.get("state_dict", state), strict=False)
    del state

    pipe = WanI2VTalkingInferenceLongPipeline(
        tokenizer=AutoTokenizer.from_pretrained(base / text["tokenizer_subpath"]),
        text_encoder=WanT5EncoderModel.from_pretrained(
            str(base / text["text_encoder_subpath"]),
            additional_kwargs=text,
            low_cpu_mem_usage=low_cpu_mem_usage,
            torch_dtype=torch.bfloat16,
        ).eval(),
        vae=AutoencoderKLWan.from_pretrained(
            str(base / vae["vae_subpath"]), additional_kwargs=vae
        ),
        transformer=transformer,
        clip_image_encoder=CLIPModel.from_pretrained(
            str(base / config["image_encoder_kwargs"]["image_encoder_subpath"])
        ).eval(),
        scheduler=FlowMatchEulerDiscreteScheduler(
            **filter_kwargs(FlowMatchEulerDiscreteScheduler, config["scheduler_kwargs"])
        ),
        wav2vec_processor=Wav2Vec2Processor.from_pretrained(wav2vec),
        wav2vec=Wav2Vec2Model.from_pretrained(wav2vec),
    )
    return pipe


def load_cuda_pipeline(checkpoint, config):
    pipe = load_pipeline(checkpoint, config)
    transformer = pipe.transformer
    replace_parameters_by_name(transformer, ["modulation"], device="cuda")
    transformer.freqs = transformer.freqs.to("cuda")
    pipe.enable_sequential_cpu_offload(device="cuda")
    return pipe


def author_audio_window(source, sample_rate, duration):
    samples, _ = librosa.load(source, sr=sample_rate, mono=True, duration=duration)
    wav = BytesIO()
    soundfile.write(wav, samples, sample_rate, format="WAV", subtype="PCM_16")
    wav.seek(0)
    return wav


def download_author_audio(source):
    cache = Path(get_dir()) / "stable-avatar"
    cache.mkdir(parents=True, exist_ok=True)
    audio = cache / f"{source['sha256']}.wav"
    if not audio.is_file():
        download_url_to_file(source["url"], str(audio), hash_prefix=source["sha256"])
    return audio


def load_audio(args, config, temporal_ratio):
    sampling = config["sampling"]
    frame_samples = sampling["sr"] // sampling["fps"]
    # The upstream loop needs more latents than its initial denoising window.
    minimum_frames = sampling["clip_length"] + temporal_ratio
    source = args.audio
    if args.author_audio:
        source = author_audio_window(
            download_author_audio(config["author_audio"]),
            sampling["sr"],
            minimum_frames / sampling["fps"],
        )
    samples, _ = librosa.load(source, sr=sampling["sr"])
    if len(samples) < minimum_frames * frame_samples:
        raise ValueError(
            f"audio must be at least {minimum_frames / sampling['fps']:.2f} seconds"
        )
    return samples


@torch.no_grad()
def generate(pipe, request, samples, sampling, temporal_ratio, device):
    height, width = sampling["height"], sampling["width"]
    num_frames = (sampling["clip_length"] - 1) // temporal_ratio * temporal_ratio + 1
    image = str(request["image"])
    video, mask, clip_image = get_image_to_video_latent(
        image, None, video_length=num_frames, sample_size=[height, width]
    )
    seed = request["seed"]
    result = pipe(
        request["prompt"],
        num_frames=num_frames,
        generator=torch.Generator(device).manual_seed(seed),
        video=video,
        mask_video=mask,
        clip_image=clip_image,
        vocal_input_values=samples,
        cond_file_path=image,
        seed=seed,
        **sampling,
    ).videos
    frames = result[0].detach().float().cpu().permute(1, 2, 3, 0).numpy()
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    write_rounded_video(frames, output, sampling["fps"])


def main(*, loader=load_cuda_pipeline, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audio", type=Path)
    group.add_argument("--author-audio", action="store_true")
    args, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = Path(wan.__file__).parents[1]
    architecture = OmegaConf.to_container(
        OmegaConf.load(source / "deepspeed_config/wan2.1/wan_civitai.yaml")
    )
    temporal_ratio = architecture["vae_kwargs"]["temporal_compression_ratio"]
    audio = load_audio(args, config, temporal_ratio)
    pipe = loader(Path(snapshot_download(**config["checkpoint"])), architecture)
    for request in requests:
        generate(pipe, request, audio, config["sampling"], temporal_ratio, device)


if __name__ == "__main__":
    main()
