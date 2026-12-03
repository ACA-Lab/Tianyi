"""Generate stop-motion-style video with the Wallace and Gromit adapter for Wan2.1."""

from functools import partial
from pathlib import Path

import torch
from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel, MixedPrecision
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

from tianyi.models.remade_wan_t2v import run_adapter


def shard_on_cpu(model, device_id):
    # FSDP owns the layer transfers while Wan samples and decodes on each rank.
    sharded = FullyShardedDataParallel(
        model,
        auto_wrap_policy=partial(
            lambda_auto_wrap_policy, lambda_fn=lambda layer: layer in model.blocks
        ),
        cpu_offload=CPUOffload(offload_params=True),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.float32,
        ),
        sync_module_states=True,
        device_id=device_id,
    )
    sharded.to = lambda device: sharded
    sharded.cpu = lambda: sharded
    return sharded


def format_prompt(prompt):
    return "walgro style, " + prompt


if __name__ == "__main__":
    run_adapter(
        Path(__file__).resolve().parent,
        __doc__,
        format_prompt=format_prompt,
        shard=shard_on_cpu,
    )
