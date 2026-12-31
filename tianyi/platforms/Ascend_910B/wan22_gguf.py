"""Run the Wan2.2 GGUF workflows on Ascend."""

import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.comfy_wan import (
    render_video,
    rgb_image,
    scalar_shifts,
    wan_workspace,
)
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


def cpu_fp8():
    import comfy_kitchen

    dequantize = comfy_kitchen.dequantize_per_tensor_fp8

    def decode(x, scale, output_type=torch.bfloat16):
        # Move the packed bytes without casting the FP8 tensor on the NPU.
        values = x.view(torch.uint8).cpu().view(x.dtype)
        return dequantize(values, scale.cpu(), output_type).to(x.device)

    return patch.object(comfy_kitchen, "dequantize_per_tensor_fp8", decode)


def generate(
    name,
    *,
    sampler,
    output,
    cache_keys,
    weights=nullcontext,
    seed_field="seed",
    fp8_text_encoder=True,
):
    requests = read_requests(__doc__, image_conditioned=True)
    root = Path(__file__).resolve().parents[2] / "models" / name
    config = json.loads((root / "config.json").read_text())
    graph = json.loads((root / "workflow.json").read_text())
    decoder = cpu_fp8() if fp8_text_encoder else nullcontext()
    with wan_workspace(config), scalar_shifts(), decoder, cpu_generator(), weights():
        models = {}
        for row in requests:
            rgb_image(row, graph, models, node="7")
            graph["5"]["inputs"]["text"] = row["prompt"]
            graph[sampler]["inputs"][seed_field] = row["seed"]
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            render_video(graph, models, output, target, cache_keys=cache_keys)
