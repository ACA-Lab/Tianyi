"""Run Pony V7 Base with its Qwen text encoder on one MLU590."""

import sys
from functools import partial, wraps
from pathlib import Path

from tianyi.platforms.MLU_590.comfy_0185 import run_workflow


def split_projection(layer, x):
    from comfy import ops

    ops.run_every_op()
    weight, bias, stream = ops.cast_bias_weight(layer, x, offloadable=True)
    try:
        # Round the first 1536 channels before accumulating the second half.
        left = x[..., :1536].float() @ weight[:, :1536].float().T
        right = x[..., 1536:].float() @ weight[:, 1536:].float().T
        return (left.half().float() + right).half()
    finally:
        ops.uncast_bias_weight(layer, weight, bias, stream)


def configure():
    from nodes import CheckpointLoaderSimple

    load = CheckpointLoaderSimple.load_checkpoint

    @wraps(load)
    def load_checkpoint(*args, **kwargs):
        result = load(*args, **kwargs)
        for block in result[0].model.diffusion_model.double_layers:
            for layer in (block.modC[1], block.modX[1], block.attn.w1v):
                layer.forward = partial(split_projection, layer)
        return result

    CheckpointLoaderSimple.load_checkpoint = load_checkpoint


if __name__ == "__main__":
    for module in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[module] = None
    import transformers

    sys.modules["triton"] = None
    transformers.utils.import_utils._triton_available = False
    run_workflow(
        Path(__file__).resolve().parents[3] / "models/pony_v7_base",
        __doc__,
        prompt_node="4",
        seed_node="8",
        save_node="10",
        configure=configure,
    )
