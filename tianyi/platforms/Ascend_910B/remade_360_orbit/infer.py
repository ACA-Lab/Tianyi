"""Animate a reference image with Remade 360 Orbit on one Ascend 910B."""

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
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = Path(__file__).resolve().parents[3] / "models/remade_360_orbit/config.json"
    family, graph = load_workflow(json.loads(config.read_text()))
    sampler = graph["12"]["inputs"]
    with wan_workspace(family, sampler["sampler_name"]) as (work, nodes):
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
            saved = nodes.SaveImage().save_images(
                frames, graph["14"]["inputs"]["filename_prefix"]
            )
            paths = [
                work / "output" / item["subfolder"] / item["filename"]
                for item in saved["ui"]["images"]
            ]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            encode_frames(paths, target)
            for path in paths:
                path.unlink()


if __name__ == "__main__":
    main()
