"""Run Ideogram 4 with its native checkpoints and per-request seeds."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from ideogram4 import Ideogram4Pipeline, Ideogram4PipelineConfig

from tianyi.models.video_diffusion import read_requests


def run_cli(
    config_path, description, configure=None, *, device="cuda", checkpoint_source=None
):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    if "threads" in config:
        torch.set_num_threads(config["threads"])
    checkpoint = snapshot_download(**{**config["base"], **(checkpoint_source or {})})
    pipe = Ideogram4Pipeline.from_pretrained(
        config=Ideogram4PipelineConfig(weights_repo=checkpoint),
        device=device,
        dtype=getattr(torch, config["dtype"]),
    )
    sampling = config["sampling"]
    if configure is not None:
        configure(pipe, config, sampling)
    for request in requests:
        image = pipe(prompts=request["prompt"], seed=request["seed"], **sampling)[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)
