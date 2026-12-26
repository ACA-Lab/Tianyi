"""Stage ComfyUI weights in pinned memory until each MLU transfer finishes."""

from collections import deque
from threading import Lock

import torch


def enable_pinned_copies(management):
    import comfy.memory_management as memory
    import comfy.ops
    import comfy.system_memory as system
    from comfy.quant_ops import QuantizedTensor, TensorCoreFP8E4M3Layout

    cast = management.cast_to
    ram = system.virtual_memory_total()
    swap = (
        0
        if system.cgroup_memory_limit() is not None
        else management.get_disk_swap_total()
    )
    limit = int(
        max(ram * 0.4, min(ram * 0.9, ram - 4 * 1024**3, ram + swap - 16 * 1024**3))
    )
    management.MAX_PINNED_MEMORY = limit
    pending = deque()
    lock = Lock()

    def reserve(size):
        for _ in range(len(pending)):
            event, buffer = pending[0]
            if event.query():
                pending.popleft()
                management.TOTAL_PINNED_MEMORY -= buffer.numel()
            else:
                pending.rotate(-1)
        if size > limit:
            return False
        while management.TOTAL_PINNED_MEMORY + size > limit:
            event, buffer = pending[0]
            event.synchronize()
            pending.popleft()
            management.TOTAL_PINNED_MEMORY -= buffer.numel()
        minimum = size + max(memory.RAM_CACHE_HEADROOM // 2, 2 * 1024**3)
        if system.virtual_memory_available() < minimum:
            memory.extra_ram_release(memory.RAM_CACHE_HEADROOM)
        return system.virtual_memory_available() >= minimum

    def allocate(weight, size, device):
        buffer = torch.empty(
            size, device=device, dtype=torch.uint8, pin_memory=device == "cpu"
        )
        (view,) = memory.interpret_gathered_like([weight], buffer)
        return buffer, view

    def copy_fp8(dest, source, non_blocking=False):
        # Copy UMT5 storage and its scalar separately. Dequantization stays in ComfyUI.
        dest._qdata.view(torch.uint8).copy_(
            source._qdata.view(torch.uint8), non_blocking=non_blocking
        )
        dest._params.scale.copy_(source._params.scale, non_blocking=non_blocking)

    def cast_to(
        weight,
        dtype=None,
        device=None,
        non_blocking=False,
        copy=False,
        stream=None,
        r=None,
    ):
        args = (weight, dtype, device, non_blocking, copy, stream, r)
        if (
            not non_blocking
            or getattr(device, "type", None) != "mlu"
            or weight.device.type != "cpu"
            or torch.compiler.is_compiling()
        ):
            return cast(*args)

        quantized = isinstance(weight, QuantizedTensor)
        if quantized:
            if not (
                weight.layout_cls is TensorCoreFP8E4M3Layout
                and weight.dtype == torch.float16
                and dtype in (None, torch.float16)
                and weight._qdata.dtype == torch.float8_e4m3fn
                and weight._qdata.is_contiguous()
                and weight._qdata.shape == weight.shape
                and weight._params.scale.dtype == torch.float32
                and weight._params.scale.numel() == 1
            ):
                return cast(*args)
        elif (
            type(weight) not in (torch.Tensor, torch.nn.Parameter)
            or not weight.is_contiguous()
            or not weight.numel()
        ):
            return cast(*args)

        size = memory.vram_aligned_size(weight)
        with lock, torch.no_grad():
            if not reserve(size):
                return cast(*args)
            buffer, staged = allocate(weight, size, "cpu")
            if quantized:
                copy_fp8(staged, weight)
            else:
                staged.copy_(weight)
            producer = (
                stream if stream is not None else torch.mlu.current_stream(device)
            )
            with torch.mlu.stream(producer):
                try:
                    if quantized:
                        if r is None:
                            _, r = allocate(weight, size, device)
                        copy_fp8(r, staged, non_blocking=True)
                    else:
                        r = cast(staged, dtype, device, True, copy, stream, r)
                finally:
                    pending.append((producer.record_event(), buffer))
                    management.TOTAL_PINNED_MEMORY += size
            return r

    # ComfyUI's registration path takes CUDA host pointers. Only pin the copies.
    management.pin_memory = lambda tensor: False
    management.unpin_memory = lambda tensor: False
    management.cast_to = comfy.ops.cast_to = cast_to
