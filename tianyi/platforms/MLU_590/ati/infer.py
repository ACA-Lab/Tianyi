"""Animate an image along point tracks with ATI on one MLU590."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.distributed.utils import _cast_forward_inputs

from tianyi.models.ati.infer import AUTHOR_TRACK, MODEL
from tianyi.models.video_diffusion import parse_video_requests
from tianyi.platforms.MLU_590.precision import set_precision


def cast_inputs(module, args, kwargs):
    # The A100 DiT uses FSDP's root input cast before patch embedding.
    return _cast_forward_inputs(torch.bfloat16, *args, **kwargs)


def load_sampler(config, checkpoint):
    from wan import WanATI
    from wan.configs import WAN_CONFIGS

    for name in ("checkpoint", "wan_components"):
        spec = config[name]
        source = Path(snapshot_download(**spec))
        for pattern in spec["allow_patterns"]:
            for file in source.glob(pattern):
                link = checkpoint / file.relative_to(source)
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(file.resolve())

    sampler = WanATI(
        config=WAN_CONFIGS["ati-14B"],
        checkpoint_dir=str(checkpoint),
        device_id=0,
        use_usp=True,
        init_on_cpu=True,
    )
    sampler.model.register_forward_pre_hook(cast_inputs, with_kwargs=True)
    return sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=AUTHOR_TRACK)
    args, requests = parse_video_requests(parser, image_conditioned=True)
    config = json.loads((MODEL / "config.json").read_text())
    for backend in (
        "transformer_engine",
        "deepspeed",
        "librosa",
        "flash_attn",
        "flash_attn_interface",
        "flash_attn_hopper",
        "sageattention",
    ):
        sys.modules[backend] = None
    set_precision()
    torch.set_num_threads(8)

    from wan.configs import MAX_AREA_CONFIGS
    from wan.utils.motion import get_tracks_inference
    from wan.utils.utils import cache_video

    with TemporaryDirectory(prefix="ati-") as directory:
        sampler = load_sampler(config, Path(directory))
        for request in requests:
            with Image.open(request["image"]) as source:
                image = source.convert("RGB")
            track = request.get("track", args.track)
            tracks = get_tracks_inference(str(track), image.height, image.width)
            video = sampler.generate(
                request["prompt"].strip(),
                image,
                tracks,
                max_area=MAX_AREA_CONFIGS[config["size"]],
                seed=request["seed"],
                **config["sampling"],
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            written = cache_video(
                tensor=video[None],
                save_file=str(output),
                fps=16,
                nrow=1,
                normalize=True,
                value_range=(-1, 1),
            )
            if written is None:
                raise RuntimeError(f"ATI failed to write {output}")


if __name__ == "__main__":
    main()
