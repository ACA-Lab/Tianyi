"""Run Remade Wan2.1 image-to-video workflows on Ascend."""

import shutil
from pathlib import Path

import torch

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
