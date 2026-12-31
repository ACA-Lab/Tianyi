"""Animate an image with the two Bullerwins Wan2.2 Q3_K_S experts."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.bullerwins_wan22_i2v_a14b_q3_k_s.weights import (
    host_weights,
)
from tianyi.platforms.Ascend_910B.comfy_klein import execute_graph
from tianyi.platforms.Ascend_910B.comfy_wan import (
    lookup,
    rgb_image,
    save_animation,
    save_video,
    scalar_shifts,
    wan_workspace,
)
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


@torch.inference_mode()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    root = (
        Path(__file__).resolve().parents[3] / "models/bullerwins_wan22_i2v_a14b_q3_k_s"
    )
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    config["server_args"][:0] = [
        "--disable-dynamic-vram",
        "--disable-pinned-memory",
        "--use-pytorch-cross-attention",
    ]
    sampler = graph["10"]["inputs"]
    settings = graph["13"]["inputs"]
    models = {}
    with (
        wan_workspace(
            config, sampler["sampler_name"], npu_solver=True, cpu_rope=False
        ) as (work, _),
        scalar_shifts(),
        host_weights(),
        cpu_generator(),
    ):
        for row in requests:
            rgb_image(row, graph, models, node="14")
            graph["5"]["inputs"]["text"] = row["prompt"]
            # Only the high-noise stage adds noise. Node 11 resumes its latent.
            sampler["noise_seed"] = row["seed"]
            frames = execute_graph(graph, lookup, models, save_node="13")
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            save_animation(frames, settings, work / "output", save_video, target)


if __name__ == "__main__":
    main()
