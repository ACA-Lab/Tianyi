"""Animate a portrait with the native OmniAvatar audio-driven pipeline."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import parse_video_requests


def load_pipeline(config, directory):
    source = Path(os.environ["OMNIAVATAR_SOURCE"])
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    wan = Path(snapshot_download(**config["wan"]))
    wav2vec = snapshot_download(**config["wav2vec"])
    parameters = yaml.safe_load((source / "configs/inference.yaml").read_text())
    parameters.update(json.loads((checkpoint / "config.json").read_text()))
    parameters.update(config["sampling"])
    parameters.update(
        reload_cfg=False,
        dit_path=",".join(
            str(wan / f"diffusion_pytorch_model-{index:05d}-of-00006.safetensors")
            for index in range(1, 7)
        ),
        text_encoder_path=str(wan / "models_t5_umt5-xxl-enc-bf16.pth"),
        vae_path=str(wan / "Wan2.1_VAE.pth"),
        wav2vec_path=wav2vec,
    )
    settings = directory / "inference.yaml"
    settings.write_text(yaml.safe_dump(parameters))

    # The author parses the YAML when importing the pipeline module.
    argv = sys.argv
    sys.argv = [
        argv[0],
        "--config",
        str(settings),
        "--exp_path",
        str(checkpoint),
        "--infer",
    ]
    try:
        from scripts import inference
    finally:
        sys.argv = argv
    return inference, inference.WanInferencePipeline(inference.args)


def generate(native, pipeline, request, directory):
    args = pipeline.args
    audio = str(request["audio"])
    condition = directory / "condition.wav"
    speech = directory / "speech.wav"
    native.set_seed(request["seed"])
    native.add_silence_to_audio_ffmpeg(audio, str(condition), args.silence_duration_s)
    video = pipeline(
        prompt=request["prompt"],
        image_path=str(request["image"]),
        audio_path=str(condition),
        seq_len=args.seq_len,
    )
    native.add_silence_to_audio_ffmpeg(
        audio, str(speech), args.silence_duration_s + 1 / args.fps
    )
    native.save_video_as_grid_and_mp4(
        video, str(directory), fps=args.fps, audio_path=str(speech)
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(directory / "000_wav.mp4", output)


def main(*, generate_clip=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    if args.requests is None and args.audio is None:
        parser.error("--prompt requires --audio")
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with TemporaryDirectory(prefix="omniavatar-") as temporary:
        directory = Path(temporary)
        native, pipeline = load_pipeline(config, directory)
        try:
            for request in requests:
                generate_clip(native, pipeline, request, directory)
                native.torch.cuda.empty_cache()
        finally:
            native.dist.destroy_process_group()


if __name__ == "__main__":
    main()
