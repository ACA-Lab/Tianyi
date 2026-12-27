"""Run Raena's Qwen-Image GGUF workflow on one Ascend 910B."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_sd import main
from tianyi.platforms.Ascend_910B.ltx_gguf import signature


def cache_bases(decode):
    cache = {}

    def unpack(tensor, dtype=None, dequant_dtype=None):
        kind = getattr(tensor, "tensor_type", None)
        if (
            getattr(kind, "name", None) not in {"Q4_0", "Q4_K", "Q5_K", "Q6_K"}
            or len(tensor.tensor_shape) != 2
        ):
            return decode(tensor, dtype, dequant_dtype)

        # The GGUF loader applies LoRAs in place after dequantization.
        raw = tensor.as_subclass(torch.Tensor)
        key = (
            signature(raw, immutable=True),
            kind,
            tuple(tensor.tensor_shape),
            dtype,
            dequant_dtype,
        )
        if key in cache:
            return cache[key].to(tensor.device, copy=True)
        weight = decode(tensor, dtype, dequant_dtype)
        cache[key] = weight.to("cpu", copy=True)
        return weight

    return unpack


@torch.inference_mode()
def render(graph, requests):
    import comfy.ldm.flux.layers as layers
    import comfy.samplers as samplers
    import nodes
    from bong_tangent import bong_tangent_scheduler
    from GGUF import NODE_CLASS_MAPPINGS, ops
    from latent_size_picker import FluxEmptyLatentSizePicker
    from rgthree.py.power_lora_loader import RgthreePowerLoraLoader

    classes = {**nodes.NODE_CLASS_MAPPINGS, **NODE_CLASS_MAPPINGS}
    handlers = {
        "FluxEmptyLatentSizePicker": FluxEmptyLatentSizePicker().execute,
        "Power Lora Loader (rgthree)": RgthreePowerLoraLoader().load_loras,
    }
    samplers.SCHEDULER_HANDLERS["bong_tangent"] = samplers.SchedulerHandler(
        handler=bong_tangent_scheduler, use_ms=True
    )
    samplers.SCHEDULER_NAMES.append("bong_tangent")
    rope = layers.rope

    def cpu_rope(pos, dim, theta):
        return rope(pos.cpu(), dim, theta).to(pos.device)

    models = {}
    with (
        patch.object(layers, "rope", cpu_rope),
        patch.object(ops, "dequantize_tensor", cache_bases(ops.dequantize_tensor)),
    ):
        for request in requests:
            graph["7"]["inputs"]["text"] = request["prompt"]
            graph["6"]["inputs"]["seed"] = request["seed"]
            frames = render_frames(
                graph,
                classes.__getitem__,
                models,
                save_node="12",
                handlers=handlers,
                cache_keys={"1", "2", "4", "8", "9", "21"},
            )
            pixels = np.clip(frames[0].cpu().numpy() * 255, 0, 255).astype(np.uint8)
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(output)


if __name__ == "__main__":
    main("raena_qwen_image", render, extra_args=("--use-pytorch-cross-attention",))
