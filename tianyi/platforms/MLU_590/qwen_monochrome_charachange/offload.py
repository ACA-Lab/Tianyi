"""Batch sequential transformer weight copies on the active MLU stream."""

from contextlib import contextmanager
from functools import wraps

import torch
from accelerate import hooks

TRANSFER_LIMIT = 64 * 1024**2
TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)


def can_copy_async(module, name, device, value, options):
    if (
        device.type != "mlu"
        or type(value) not in TENSOR_TYPES
        or value.device.type != "cpu"
        or value.grad is not None
        or not value.is_contiguous()
        or value.is_pinned()
        or options.get("dtype") is not None
        or options.get("fp16_statistics") is not None
    ):
        return False
    parent, _, leaf = name.rpartition(".")
    tensor = getattr(module.get_submodule(parent), leaf)
    return (
        type(tensor) in TENSOR_TYPES
        and tensor.device.type == "meta"
        and tensor.grad is None
        and tensor.shape == value.shape
        and tensor.dtype == value.dtype
    )


@contextmanager
def batch_transfers(transformer):
    move = hooks.set_module_tensor_to_device
    forward = transformer.forward
    active = False
    stream = None
    pending = 0
    sources = []

    def flush():
        nonlocal pending
        if sources:
            stream.synchronize()
            sources.clear()
            pending = 0

    @wraps(move)
    def move_weight(module, name, device, value=None, **options):
        nonlocal pending, stream
        options["clear_cache"] = False
        target = (
            torch.device("mlu", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if active and can_copy_async(module, name, target, value, options):
            current = torch.mlu.current_stream(target)
            size = value.numel() * value.element_size()
            if current != stream or pending + size > TRANSFER_LIMIT:
                flush()
            stream = current
            # Keep CPU storage alive through the asynchronous copy.
            sources.append(value)
            pending += size
            options["non_blocking"] = True
            result = move(module, name, device, value=value, **options)
            if pending >= TRANSFER_LIMIT:
                flush()
            return result
        if active and target.type != "meta":
            flush()
        return move(module, name, device, value=value, **options)

    @wraps(forward)
    def transformer_forward(*args, **kwargs):
        nonlocal active
        active = True
        try:
            return forward(*args, **kwargs)
        finally:
            active = False
            flush()

    hooks.set_module_tensor_to_device = move_weight
    transformer.forward = transformer_forward
    try:
        yield
    finally:
        transformer.forward = forward
        hooks.set_module_tensor_to_device = move
