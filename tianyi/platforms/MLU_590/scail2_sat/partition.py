"""Split the full SCAIL-2 checkpoint across two SAT ranks."""

import torch


def split(tensor, axis, stride, rank):
    # Keep each rank's share of every projection in a packed QKV layer.
    ratios = [1] * stride if isinstance(stride, int) else stride
    unit, remainder = divmod(tensor.size(axis), 2 * sum(ratios))
    if remainder:
        raise ValueError(
            f"Cannot split {tensor.shape} along axis {axis} with stride {stride}"
        )
    groups = tensor.split([2 * unit * ratio for ratio in ratios], dim=axis)
    return torch.cat([group.chunk(2, dim=axis)[rank] for group in groups], dim=axis)


def partition(module, state):
    from sat.mpu import get_model_parallel_rank, get_model_parallel_world_size
    from sat.mpu.layers import ColumnParallelLinear, RowParallelLinear

    if get_model_parallel_world_size() != 2:
        raise ValueError("SCAIL-2 requires two tensor-parallel ranks")
    rank = get_model_parallel_rank()
    local = module.state_dict()
    count = 0
    for key, tensor in state.items():
        if key not in local or tensor.shape == local[key].shape:
            continue
        name, field = key.rsplit(".", 1)
        layer = module.get_submodule(name)
        if isinstance(layer, ColumnParallelLinear) and field in ("weight", "bias"):
            part = split(tensor, 0, layer.stride, rank)
        elif isinstance(layer, RowParallelLinear) and field == "weight":
            part = split(tensor, 1, 1, rank)
        else:
            raise ValueError(f"Unexpected parallel parameter {key}")
        if part.shape != local[key].shape:
            raise ValueError(f"{key} expects {local[key].shape}, got {part.shape}")
        state[key] = part
        count += 1
    if count != 520:
        raise ValueError(f"Expected 520 sharded tensors per rank, found {count}")
