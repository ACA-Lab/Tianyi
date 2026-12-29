"""Generate a Wan2.2 Bernini video with the two scaled FP8 experts."""

import json
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.comfy_video import image_requests
from tianyi.models.video_diffusion import write_video
from tianyi.models.wan22_bernini_fp8.infer import HERE, resolve_weight
from tianyi.platforms.Ascend_910B import comfy_quantization
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import lookup, wan_workspace


def read_frames(directory, entries):
    for entry in entries:
        path = directory / entry["subfolder"] / entry["filename"]
        with Image.open(path) as image:
            yield image.convert("RGB")


@torch.inference_mode()
def main():
    requests = image_requests(__doc__)
    config = json.loads((HERE / "config.json").read_text())
    graph = json.loads((HERE / "workflow.json").read_text())
    with wan_workspace(config, resolve=resolve_weight) as (work, nodes):
        comfy_quantization.install()
        models = {}
        save = nodes.SaveImage()
        for i, row in enumerate(requests):
            name = f"input-{i:03d}.png"
            with Image.open(row["image"]) as image:
                image.convert("RGB").save(work / "input" / name)
            graph["14"]["inputs"]["image"] = name
            graph["2"]["inputs"]["text"] = row["prompt"]
            graph["10"]["inputs"]["noise_seed"] = row["seed"]
            prefix = f"clip-{i:03d}"
            graph["13"]["inputs"]["filename_prefix"] = prefix

            # Reuse the negative prompt and both shifted experts across requests.
            frames = render_frames(
                graph, lookup, models, save_node="13", cache_keys=("3", "7", "8")
            )
            saved = save.save_images(frames, prefix, prompt=graph)
            images = read_frames(work / "output", saved["ui"]["images"])
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            write_video(images, target, config["fps"])


if __name__ == "__main__":
    main()
