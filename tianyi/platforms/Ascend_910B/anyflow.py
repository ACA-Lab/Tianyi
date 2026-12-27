"""Run a Wan pipeline with the checkpoint's noise source and video encoder."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_pipeline(model, config):
    pipe = model.load_pipeline(config)
    pipe.use_cpu_noise = config["generator_device"] == "cpu"
    pipe.stage_models = config["placement"] == "sequential"
    if not pipe.stage_models:
        pipe.to("npu:0")
    return pipe


def run(model, save_video):
    requests = read_requests(model.__doc__)
    use_fp32()
    config = json.loads(Path(model.__file__).with_name("config.json").read_text())
    pipe = load_pipeline(model, config)
    with torch.inference_mode():
        for row in requests:
            generator = torch.Generator().manual_seed(row["seed"])
            video = pipe(
                prompt=row["prompt"], generator=generator, **config["sampling"]
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_video(video.frames[0], str(output), fps=config["fps"])
