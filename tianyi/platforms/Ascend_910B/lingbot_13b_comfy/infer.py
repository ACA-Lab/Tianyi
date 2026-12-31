"""Animate an image with the LingBot 1.3B ComfyUI nodes."""

import json
import shutil
from pathlib import Path

import imageio_ffmpeg
import torch

from tianyi.models.comfy_video import image_requests
from tianyi.models.ltxv_webp import encode_webp_h264
from tianyi.platforms.Ascend_910B.comfy_klein import execute_graph
from tianyi.platforms.Ascend_910B.comfy_wan import save_animation, wan_workspace
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


def encode(webp, output, fps):
    encode_webp_h264(
        [webp],
        output,
        fps=fps,
        faststart=True,
        ffmpeg=imageio_ffmpeg.get_ffmpeg_exe(),
        threads=15,
    )


def main():
    requests = image_requests(__doc__)
    root = Path(__file__).resolve().parents[3] / "models" / "lingbot_13b_comfy"
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    graph["2"]["inputs"]["device"] = "npu"
    torch.set_num_threads(4)
    with wan_workspace(config, disable_hf32=False) as (work, nodes), cpu_generator():
        from ComfyUI_Rebels_LingBot import lingbot_nodes

        def lookup(name):
            if name == "LoadImage":
                return nodes.LoadImage
            return lingbot_nodes.NODE_CLASS_MAPPINGS[name]

        models = {}
        for row in requests:
            shutil.copyfile(
                row["image"], work / "input" / graph["1"]["inputs"]["image"]
            )
            graph["3"]["inputs"]["prompt"] = row["prompt"]
            graph["4"]["inputs"]["seed"] = row["seed"]
            frames = execute_graph(
                graph, lookup, models, save_node="5", cache_keys=("2",)
            )
            output = Path(row["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            save_animation(
                frames, graph["5"]["inputs"], work / "output", encode, output
            )


if __name__ == "__main__":
    main()
