"""Generate an audio-conditioned dance video with MusicInfuser."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

FRAMES = 145


def download_weights():
    mochi = Path(
        snapshot_download(
            "genmo/mochi-1-preview",
            revision="14be5fcea23095ed330cb214647916a451e38b6e",
            allow_patterns=["dit.safetensors", "decoder.safetensors"],
        )
    )
    adapter = hf_hub_download(
        "susunghong/MusicInfuser",
        "musicinfuser.safetensors",
        revision="c97201800c6be90fedfc85157cf78eab29744972",
    )
    text = snapshot_download(
        "google/t5-v1_1-xxl",
        revision="3db67ab1af984cf10548a73467f0e5bca2aaaeb2",
        allow_patterns=[
            "config.json",
            "pytorch_model.bin",
            "spiece.model",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "generation_config.json",
        ],
    )
    audio = Path(
        snapshot_download(
            "FrancisRing/StableAvatar",
            revision="181c0c25d761e0bfa00290cc06f5f769b7feba2c",
            allow_patterns=[
                "wav2vec2-base-960h/*.json",
                "wav2vec2-base-960h/model.safetensors",
            ],
        )
    )
    return mochi, adapter, text, audio / "wav2vec2-base-960h"


def decode(mochi, work, output):
    import torch
    from genmo.mochi_preview.pipelines import (
        DecoderModelFactory,
        decode_latents_tiled_spatial,
        move_to_device,
    )
    from musicinfuser_source import save_video_with_audio

    decoder = DecoderModelFactory(
        model_path=str(mochi / "decoder.safetensors")
    ).get_model(
        local_rank=0,
        device_id="cpu",
        world_size=1,
    )
    latent = torch.load(work / "latents.pt", map_location="cpu", weights_only=True)
    with torch.inference_mode(), move_to_device(decoder, torch.device("cuda:0")):
        frames = decode_latents_tiled_spatial(
            decoder, latent.cuda(), num_tiles_w=4, num_tiles_h=2
        )
        pixels = frames[0].cpu().numpy()
    if len(pixels) != FRAMES:
        raise ValueError(f"Decoder returned {len(pixels)} frames, expected {FRAMES}")
    soundtrack = (work / "soundtrack.txt").read_text()
    intermediate = work / "generated.mp4"
    save_video_with_audio(pixels, str(intermediate), soundtrack)
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,nb_frames",
            "-of",
            "json",
            intermediate,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = {
        stream["codec_type"]: stream for stream in json.loads(probe.stdout)["streams"]
    }
    if "audio" not in streams or int(streams["video"]["nb_frames"]) != FRAMES:
        raise ValueError("Muxed result must contain audio and 145 video frames")
    output.parent.mkdir(parents=True, exist_ok=True)
    probing_output = output.with_suffix(".partial.mp4")

    shutil.copyfile(intermediate, probing_output)
    probing_output.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mochi, adapter, text, audio_encoder = download_weights()
    with TemporaryDirectory(prefix="musicinfuser-") as directory:
        work = Path(directory)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tianyi.models.musicinfuser._sample",
                str(mochi / "dit.safetensors"),
                adapter,
                text,
                audio_encoder,
                args.audio.resolve(),
                args.prompt,
                str(args.seed),
                work,
            ],
            check=True,
        )
        decode(mochi, work, args.output)


if __name__ == "__main__":
    main()
