"""Run the Flex.1-alpha workflow on Ascend 910B."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from tianyi.platforms.Ascend_910B.comfy_flux import rms_norm
from tianyi.platforms.Ascend_910B.comfy_klein import render_frames
from tianyi.platforms.Ascend_910B.comfy_sd import main
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator


def load_checkpoint(ckpt_name):
    import comfy.sd
    import comfy.utils
    import folder_paths

    path = folder_paths.get_full_path_or_raise("checkpoints", ckpt_name)
    state, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    # Keep the checkpoint's FP8 T5 weights on CPU throughout prompt encoding.
    devices = {
        key: torch.device("cpu")
        for key in ("load_device", "offload_device", "initial_device")
    }
    return comfy.sd.load_state_dict_guess_config(
        state,
        output_vae=True,
        output_clip=True,
        embedding_directory=folder_paths.get_folder_paths("embeddings"),
        metadata=metadata,
        te_model_options=devices,
    )[:3]


@torch.inference_mode()
def render(graph, requests):
    import comfy.ldm.flux.layers as layers
    import comfy.ops as ops
    import nodes
    from comfy_extras.nodes_flux import FluxGuidance
    from comfy_extras.nodes_sd3 import EmptySD3LatentImage

    rope = layers.rope
    norm = ops.disable_weight_init.RMSNorm
    forward = norm.forward

    def cpu_rope(pos, dim, theta):
        return rope(pos.cpu(), dim, theta).to(pos.device)

    def normalize(layer, x):
        if x.device.type != "npu" or x.dtype != torch.bfloat16:
            return forward(layer, x)
        ops.run_every_op()
        if not (
            layer.comfy_cast_weights or layer.weight_function or layer.bias_function
        ):
            return rms_norm(x, layer.weight, layer.eps)
        weight, bias, stream = ops.cast_bias_weight(layer, x, offloadable=True)
        try:
            return rms_norm(x, weight, layer.eps)
        finally:
            ops.uncast_bias_weight(layer, weight, bias, stream)

    models = {}
    handlers = {
        "CheckpointLoaderSimple": load_checkpoint,
        "EmptySD3LatentImage": EmptySD3LatentImage.execute,
        "FluxGuidance": FluxGuidance.execute,
    }
    with (
        cpu_generator(),
        patch.object(layers, "rope", cpu_rope),
        patch.object(norm, "forward", normalize),
    ):
        for request in requests:
            graph["2"]["inputs"]["text"] = request["prompt"]
            graph["5"]["inputs"]["seed"] = request["seed"]
            frames = render_frames(
                graph,
                nodes.NODE_CLASS_MAPPINGS.__getitem__,
                models,
                save_node="7",
                handlers=handlers,
                cache_keys=("3", "4"),
            )
            pixels = np.clip(frames[0].cpu().numpy() * 255, 0, 255).astype(np.uint8)
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(output)


if __name__ == "__main__":
    main("flex_1_alpha", render)
