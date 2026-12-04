"""Edit images with the author's Emu3.5-Image X2I sampler."""

import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from configs import example_config_x2i
from huggingface_hub import snapshot_download
from inference import inference
from src.proto.emu_pb import Story
from src.utils.model_utils import build_emu3p5

from tianyi.models.image_to_image import read_requests


def load_pipeline(settings):
    model_dir = snapshot_download(
        **settings["model"],
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model.safetensors.index.json",
            "model-*.safetensors",
        ],
    )
    vision_dir = snapshot_download(
        **settings["vision_tokenizer"],
        allow_patterns=["config.yaml", "model.ckpt"],
    )
    source = Path(example_config_x2i.__file__).parents[1]
    max_memory = {
        int(device) if device.isdecimal() else device: limit
        for device, limit in settings["max_memory"].items()
    }
    return build_emu3p5(
        model_dir,
        str(source / "src/tokenizer_emu3_ibq"),
        vision_dir,
        vq_type=example_config_x2i.vq_type,
        model_device=example_config_x2i.hf_device,
        vq_device=example_config_x2i.vq_device,
        max_memory=max_memory,
    )


def edit(pipe, cfg, request, work_dir):
    seed = request["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cfg.seed = seed
    cfg.save_path = str(work_dir)
    cfg.prompts = [
        (
            "edit",
            {
                "prompt": request["prompt"],
                "reference_image": [str(Path(request["image"]).resolve())],
            },
        )
    ]
    inference(cfg, *pipe)

    story = Story.FromString((work_dir / "proto/edit.pb").read_bytes())
    (image,) = (
        item.image.image_data
        for clip in story.clips
        for segment in clip.segments
        for item in segment.images
        if item.image.image_data
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(image)


def main():
    requests = read_requests(__doc__)
    settings = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(settings)
    tokenizer = pipe[1]
    cfg = SimpleNamespace(**vars(example_config_x2i))
    cfg.special_token_ids = {
        name: tokenizer.encode(token)[0] for name, token in cfg.special_tokens.items()
    }
    with TemporaryDirectory() as directory:
        for index, request in enumerate(requests):
            edit(pipe, cfg, request, Path(directory) / str(index))


if __name__ == "__main__":
    main()
