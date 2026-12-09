"""Animate a portrait with SkyReels V3 A2V on MLU590."""

import argparse
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from skyreels_v3.configs import WAN_CONFIGS
from skyreels_v3.pipelines import talking_avatar_pipeline

from tianyi.models.skyreels_v3_a2v import infer as skyreels
from tianyi.models.video_diffusion import parse_video_requests
from tianyi.platforms.MLU_590.skyreels_v3_a2v.fp8 import quantize_for_offload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    if args.requests is None and args.audio is None:
        parser.error("--prompt requires --audio")

    torch.mlu.set_device(0)
    torch.backends.cudnn.deterministic = True
    config = json.loads(Path(skyreels.__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    quantize = talking_avatar_pipeline.quantize_
    talking_avatar_pipeline.quantize_ = partial(quantize_for_offload, quantize)
    try:
        pipe = talking_avatar_pipeline.TalkingAvatarPipeline(
            config=WAN_CONFIGS["talking-avatar-19B"],
            model_path=checkpoint,
            device_id=0,
            rank=0,
            use_usp=False,
            offload=True,
            low_vram=True,
        )
    finally:
        talking_avatar_pipeline.quantize_ = quantize
    for request in requests:
        with TemporaryDirectory(prefix="skyreels-a2v-") as directory:
            skyreels.generate(
                pipe,
                checkpoint,
                request,
                config,
                Path(directory),
                seed_all=torch.mlu.manual_seed_all,
            )
        torch.mlu.empty_cache()


if __name__ == "__main__":
    main()
