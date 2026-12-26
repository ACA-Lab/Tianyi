"""Run TwinFlow's native text-to-image sampler over single or batch requests."""

import json
from functools import partial
from pathlib import Path

from huggingface_hub import snapshot_download
from torchvision.utils import save_image
from unified_sampler import UnifiedSampler

from tianyi.models.video_diffusion import read_requests


def run(
    load_model, config_path, description, *, float_output=False, sampling_loop=None
):
    requests = read_requests(description)
    config = json.loads(config_path.read_text())
    snapshot = Path(snapshot_download(**config["checkpoint"]))
    model = load_model(snapshot / config["subfolder"])
    sampler = partial(
        sampling_loop or UnifiedSampler().sampling_loop, **config["sampler"]
    )
    for request in requests:
        pixels = model.sample(
            [request["prompt"]],
            cfg_scale=0.0,
            seed=request["seed"],
            height=1024,
            width=768,
            sampler=sampler,
            return_traj=False,
        ).squeeze(0)
        if float_output:
            pixels = pixels.float().cpu()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        save_image((pixels + 1) / 2, output)
