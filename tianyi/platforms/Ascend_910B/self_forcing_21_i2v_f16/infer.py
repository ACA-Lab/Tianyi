"""Animate an RGB reference with Self-Forcing 2.1 and the Wan VACE workflow."""

import json
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.comfy_video import image_requests
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import (
    lookup,
    save_animation,
    save_video,
    wan_workspace,
)


@torch.inference_mode()
def main():
    requests = image_requests(__doc__)
    root = Path(__file__).resolve().parents[3] / "models/self_forcing_21_i2v_f16"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    inputs = {key: node["inputs"] for key, node in graph.items()}

    with wan_workspace(config, inputs["9"]["sampler_name"], npu_solver=True) as (
        work,
        nodes,
    ):
        import folder_paths
        from gguf_nodes.nodes import UnetLoaderGGUF

        folder_paths.set_input_directory(str(work / "input"))
        models = {
            "2": nodes.CLIPLoader().load_clip(**inputs["2"]),
            "1": UnetLoaderGGUF().load_unet(**inputs["1"]),
            "3": nodes.VAELoader().load_vae(**inputs["3"]),
        }
        for row in requests:
            with Image.open(row["image"]) as image:
                image.convert("RGB").save(work / "input" / inputs["4"]["image"])
            inputs["5"]["text"] = row["prompt"]
            inputs["9"]["seed"] = row["seed"]
            frames = render_frames(
                graph, lookup, models, save_node="12", cache_keys=("6", "8")
            )
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            save_animation(frames, inputs["12"], work / "output", save_video, target)


if __name__ == "__main__":
    main()
