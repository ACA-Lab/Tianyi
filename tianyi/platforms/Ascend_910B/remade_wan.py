"""Run Remade Wan2.1 image-to-video workflows on Ascend."""

import json
import shutil
from pathlib import Path

import torch

from tianyi.models.png_video import encode_frames
from tianyi.models.remade_wan_i2v import load_workflow
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B import comfy_quantization
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import lookup, wan_workspace


@torch.inference_mode()
def generate(config, graph, requests, save):
    sampler = graph["12"]["inputs"]
    with wan_workspace(config, sampler["sampler_name"]) as (work, _):
        comfy_quantization.install()
        comfy_quantization.install_writeback()
        models = {}
        for row in requests:
            shutil.copyfile(
                row["image"], work / "input" / graph["9"]["inputs"]["image"]
            )
            graph["5"]["inputs"]["text"] = row["prompt"]
            sampler["seed"] = row["seed"]
            frames = render_frames(
                graph, lookup, models, save_node="14", cache_keys=("3", "6", "8")
            )
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            save(frames, graph, work / "output", target)


def save_frames(frames, graph, folder, target):
    import nodes

    prefix = graph["14"]["inputs"]["filename_prefix"]
    saved = nodes.SaveImage().save_images(frames, prefix)
    paths = [
        folder / item["subfolder"] / item["filename"] for item in saved["ui"]["images"]
    ]
    encode_frames(paths, target)
    for path in paths:
        path.unlink()


def save_video(frames, graph, folder, target):
    from comfy_api.latest._io import HiddenHolder
    from comfy_extras.nodes_video import CreateVideo, SaveVideo

    video = CreateVideo.execute(images=frames, fps=graph["14"]["inputs"]["fps"])[0]
    SaveVideo.hidden = HiddenHolder("15", graph, None, None, None, None)
    SaveVideo.execute(**{**graph["15"]["inputs"], "video": video})
    (clip,) = folder.glob("*.mp4")
    shutil.move(clip, target)


def generate_video(model, description, *, format_prompt=None):
    requests = read_requests(description, image_conditioned=True)
    if format_prompt is not None:
        for row in requests:
            row["prompt"] = format_prompt(row["prompt"])
    root = Path(__file__).resolve().parents[2] / "models" / model
    config = json.loads((root / "config.json").read_text())
    if "adapter" in config:
        family, graph = load_workflow(config)
        generate(family, graph, requests, save_frames)
    else:
        graph = json.loads((root / "workflow.json").read_text())
        generate(config, graph, requests, save_video)
