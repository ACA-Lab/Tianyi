"""Animate a portrait with the native SkyReels V3 audio-to-video pipeline."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import imageio.v2 as imageio
import torch
from huggingface_hub import snapshot_download
from skyreels_v3.configs import WAN_CONFIGS
from skyreels_v3.pipelines import TalkingAvatarPipeline
from skyreels_v3.utils.avatar_preprocess import preprocess_audio

from tianyi.models.video_diffusion import parse_video_requests


def generate(pipe, checkpoint, request, config, work, *, seed_all=None):
    inputs = {
        "prompt": request["prompt"],
        "cond_image": str(request["image"]),
        "cond_audio": {"person1": str(request["audio"])},
    }
    inputs, _ = preprocess_audio(checkpoint, inputs, str(work))
    seed = request["seed"]
    torch.manual_seed(seed)
    (seed_all or torch.cuda.manual_seed_all)(seed)
    frames = pipe.generate(input_data=inputs, seed=seed, **config["sampling"])
    silent = work / "video.mp4"
    imageio.mimwrite(
        str(silent),
        frames,
        fps=config["fps"],
        quality=8,
        output_params=["-loglevel", "error"],
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            silent,
            "-i",
            inputs["video_audio"],
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-shortest",
            output,
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    if args.requests is None and args.audio is None:
        parser.error("--prompt requires --audio")
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    torch.backends.cudnn.deterministic = True
    pipe = TalkingAvatarPipeline(
        config=WAN_CONFIGS["talking-avatar-19B"],
        model_path=checkpoint,
        device_id=0,
        rank=0,
        use_usp=False,
        offload=True,
        low_vram=True,
    )
    for request in requests:
        with TemporaryDirectory(prefix="skyreels-a2v-") as directory:
            generate(pipe, checkpoint, request, config, Path(directory))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
