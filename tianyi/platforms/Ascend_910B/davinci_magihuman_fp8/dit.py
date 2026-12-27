"""Keep the MagiHuman transformer blocks on the NPU and the projections on CPU."""

import torch
from inference.infra.checkpoint.load_model_checkpoint import (
    load_sharded_safetensors_parallel_with_progress,
)
from inference.model.dit import DiTModel


def load_dit(config, device):
    with torch.device("meta"):
        model = DiTModel(config.arch_config)

    weights = load_sharded_safetensors_parallel_with_progress(config.engine_config.load)
    for name, param in model.state_dict().items():
        weight = weights[name]
        if weight.dtype == torch.float8_e4m3fn:
            # Apply the publisher's per-matrix scale once before moving to the NPU.
            scale = weights.pop(f"{name}.__fp8_scale")
            weight = weight.bfloat16() * scale.bfloat16()
        target = device if name.startswith("block.") else "cpu"
        weights[name] = weight.to(device=target, dtype=param.dtype)
    model.load_state_dict(weights, strict=True, assign=True)

    def to_npu(module, args, kwargs):
        for key in ("permute_mapping", "inv_permute_mapping"):
            kwargs[key] = kwargs[key].to(device)
        return tuple(x.to(device) for x in args), kwargs

    def to_cpu(module, args, output):
        return output.cpu()

    model.block.register_forward_pre_hook(to_npu, with_kwargs=True)
    model.block.register_forward_hook(to_cpu)
    return model.eval().requires_grad_(False)
