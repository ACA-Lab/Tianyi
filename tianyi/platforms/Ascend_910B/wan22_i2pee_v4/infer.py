"""Run the Wan2.2 I2Pee V4 graph with its two FP16 experts on Ascend."""

import json
from pathlib import Path

import torch

from tianyi.models.video_diffusion import read_requests, write_truncated_video
from tianyi.models.wan22_i2pee_v4.infer import MODEL_DIR, load_workflow
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_wan import lookup, start_image, wan_workspace
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


@torch.inference_mode()
def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config, graph = load_workflow(json.loads((MODEL_DIR / "config.json").read_text()))
    sampler = graph["400"]["inputs"]
    with (
        wan_workspace(config, sampler["sampler_name"], npu_solver=True, cpu_rope=False),
        cpu_generator(),
    ):
        from tianyi.models.wan22_i2pee_v4.nodes.wan22_native_shards import (
            NODE_CLASS_MAPPINGS,
        )

        def node(name):
            return NODE_CLASS_MAPPINGS.get(name) or lookup(name)

        models = {}
        for row in requests:
            start_image(row, graph, models, node="304")
            graph["301"]["inputs"]["text"] = row["prompt"]
            sampler["noise_seed"] = row["seed"]
            frames = render_frames(
                graph,
                node,
                models,
                save_node="403",
                cache_keys=("100", "101", "102", "200", "201", "202", "302"),
            )
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            write_truncated_video((frame.cpu().numpy() for frame in frames), target, 16)


if __name__ == "__main__":
    main()
