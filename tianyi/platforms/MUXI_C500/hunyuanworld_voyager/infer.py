"""Run HunyuanWorld-Voyager on MetaX C500."""

import torch

from tianyi.models.hunyuanworld_voyager.infer import main


def prepare_request(sampler, request):
    noise_path = request.get("initial_noise")
    sampler.pipeline.initial_noise = (
        torch.load(noise_path, map_location="cpu", weights_only=True)
        if noise_path is not None
        else None
    )


if __name__ == "__main__":
    main(
        crop_encoder="/opt/tianyi/ffmpeg44/bin/ffmpeg",
        prepare_request=prepare_request,
    )
