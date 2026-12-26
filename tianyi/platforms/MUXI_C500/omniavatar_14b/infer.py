"""Animate a portrait with OmniAvatar 14B on MetaX C500."""

import os

import torch

from tianyi.models.omniavatar_14b.infer import generate, main


def generate_clip(native, pipeline, request, directory):
    if "initial_noise" in request:
        pipeline.pipe.initial_noise = torch.load(
            request["initial_noise"], map_location="cpu", weights_only=True
        )
    generate(native, pipeline, request, directory)


if __name__ == "__main__":
    os.environ["OMNIAVATAR_SOURCE"] = "/opt/tianyi/omniavatar"
    os.environ["PATH"] = "/opt/tianyi/terra/bin:" + os.environ["PATH"]
    os.environ["IMAGEIO_FFMPEG_EXE"] = (
        "/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2"
    )
    main(generate_clip=generate_clip)
