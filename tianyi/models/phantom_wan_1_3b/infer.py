"""Generate a subject-conditioned video with Phantom-Wan 1.3B."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from phantom_wan import Phantom_Wan_S2V
from phantom_wan.configs import WAN_CONFIGS
from PIL import Image, ImageOps
from torchvision.utils import make_grid

from tianyi.models.video_diffusion import read_requests, write_video


def prepare_reference(path, size):
    width, height = size
    with Image.open(path) as source:
        image = source.convert("RGB")
    aspect_ratio = image.width / image.height
    if aspect_ratio > width / height:
        scaled = (width, int(width / aspect_ratio))
    else:
        scaled = (int(height * aspect_ratio), height)
    image = image.resize(scaled, Image.Resampling.LANCZOS)
    horizontal, vertical = width - image.width, height - image.height
    padding = (
        horizontal // 2,
        vertical // 2,
        horizontal - horizontal // 2,
        vertical - vertical // 2,
    )
    return ImageOps.expand(image, padding, fill="white")


def main(*, inference_context=nullcontext):
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    model = Phantom_Wan_S2V(
        config=WAN_CONFIGS["s2v-1.3B"],
        checkpoint_dir=snapshot_download(**config["wan_components"]),
        phantom_ckpt=hf_hub_download(**config["checkpoint"]),
        device_id=0,
    )
    for request in requests:
        reference = prepare_reference(request["image"], sampling["size"])
        with inference_context():
            video = model.generate(
                request["prompt"], [reference], seed=request["seed"], **sampling
            )
        frames = (
            (make_grid(frame, nrow=1, normalize=True, value_range=(-1, 1)) * 255)
            .to(torch.uint8)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
            for frame in video[None].unbind(2)
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(frames, output, config["fps"])


if __name__ == "__main__":
    main()
