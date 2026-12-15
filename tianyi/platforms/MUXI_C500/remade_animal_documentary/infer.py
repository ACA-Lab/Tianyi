"""Generate an Animal Documentary clip with Wan2.1 on one MetaX C500."""

import json
from pathlib import Path

import torch

from tianyi.models.remade_animal_documentary import infer
from tianyi.models.remade_wan_t2v import generate_requests
from tianyi.models.video_diffusion import read_requests


def place_transformer(model, device_id):
    return model.bfloat16().to(torch.device("cuda", device_id))


if __name__ == "__main__":
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    config["sampling"]["offload_model"] = True
    generate_requests(
        config,
        read_requests(__doc__),
        format_prompt=infer.format_prompt,
        shard=place_transformer,
    )
