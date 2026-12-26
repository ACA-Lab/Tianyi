"""Generate an SDXL image using Stability AI's rank-128 depth Control-LoRA."""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.comfy_video import (
    comfy_server,
    download_weight,
    image_requests,
    prepare_workspace,
    save_output,
)
from tianyi.models.midas_depth import MidasDepth


def download_model(spec, *, work):
    if "files" not in spec:
        return download_weight(spec)
    base = work / "sdxl"
    for name in spec["files"]:
        cached = hf_hub_download(spec["repo_id"], name, revision=spec["revision"])
        dest = base / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(cached)
    return base


def prepare_depths(requests, directory, estimate):
    for index, request in enumerate(requests):
        with Image.open(request["image"]) as image:
            estimate(image.convert("RGB")).save(directory / f"depth_{index:04d}.png")


def run(description, *, depth_factory, empty_cache, server_module=None):
    requests = image_requests(description)
    model_dir = Path(__file__).resolve().parent
    config = json.loads((model_dir / "config.json").read_text())
    graph = json.loads((model_dir / "workflow.json").read_text())
    with TemporaryDirectory() as temp:
        work = Path(temp)
        prepare_workspace(work, config["models"], partial(download_model, work=work))
        prepare_depths(
            requests, work / "input", depth_factory(config["depth_estimator"])
        )
        empty_cache()
        with comfy_server(
            work, config["server_args"], server_module=server_module
        ) as server:
            for index, request in enumerate(requests):
                graph["3"]["inputs"]["text"] = request["prompt"]
                graph["11"]["inputs"]["image"] = f"depth_{index:04d}.png"
                graph["20"]["inputs"]["seed"] = int(request["seed"])
                graph["22"]["inputs"]["filename_prefix"] = f"geneval_{index:04d}"
                save_output(server, work, graph, request["output"], save_node="22")


if __name__ == "__main__":
    run(
        __doc__,
        depth_factory=partial(MidasDepth, attn_implementation="eager"),
        empty_cache=torch.cuda.empty_cache,
    )
