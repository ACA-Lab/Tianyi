"""Prefetch the next FLUX block while the current block runs on C500."""

import torch
from accelerate.utils import set_module_tensor_to_device


def offload_blocks(model, device):
    device = torch.device(device)
    for name, child in model.named_children():
        if name not in ("transformer_blocks", "single_transformer_blocks"):
            child.to(device)

    blocks = [*model.transformer_blocks, *model.single_transformer_blocks]
    host = []
    for block in blocks:
        tensors = [*block.named_parameters(), *block.named_buffers()]
        state = {k: v.detach().cpu().pin_memory() for k, v in tensors}
        for key in state:
            set_module_tensor_to_device(block, key, "meta")
        host.append(state)

    stream = torch.cuda.Stream()
    staged = {}

    def prefetch(index):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            staged[index] = {
                k: v.to(device, non_blocking=True) for k, v in host[index].items()
            }

    def hooks(index):
        def load(block, args):
            if index == 0:
                prefetch(0)
            current = torch.cuda.current_stream()
            current.wait_stream(stream)
            tensors = staged.pop(index)
            if index + 1 < len(blocks):
                prefetch(index + 1)
            for key, value in tensors.items():
                value.record_stream(current)
                set_module_tensor_to_device(block, key, device, value=value)

        def release(block, args, result):
            for key in host[index]:
                set_module_tensor_to_device(block, key, "meta")

        return load, release

    for index, block in enumerate(blocks):
        before, after = hooks(index)
        block.register_forward_pre_hook(before)
        block.register_forward_hook(after)
