"""Transfer each four-block group without copying immutable weights back to CPU."""

import torch


class PackedBlock:
    def __init__(self, block):
        self.weights = dict(block.named_parameters())
        self.host = {key: p.detach() for key, p in self.weights.items()}
        self.spans = {}
        self.size = 0
        for key, tensor in self.host.items():
            if key.startswith(("self_attn.q.", "self_attn.k.", "self_attn.v.")):
                continue
            start = (self.size + 255) // 256 * 256
            self.size = start + tensor.numel()
            self.spans[key] = slice(start, self.size)

    def load(self, scratch, device):
        for key, span in self.spans.items():
            scratch[span].copy_(self.host[key].view(-1))
        data = scratch[: self.size].to(device)
        for key, span in self.spans.items():
            self.weights[key].data = data[span].view_as(self.host[key])

        # The original Q, K and V projections share the fused projection's storage.
        for name in ("weight", "bias"):
            fused = self.weights[f"self_attn.to_qkv.{name}"]
            for letter, tensor in zip("qkv", fused.chunk(3)):
                self.weights[f"self_attn.{letter}.{name}"].data = tensor

    def restore(self):
        for key, weight in self.weights.items():
            weight.data = self.host[key]


class PackedGroup:
    def __init__(self, group, scratch):
        self.device = group.onload_device
        self.blocks = [PackedBlock(block) for block in group.modules]
        self.scratch = scratch

    def load(self):
        for block in self.blocks:
            block.load(self.scratch, self.device)

    def unload(self):
        torch.mlu.current_stream().synchronize()
        for block in self.blocks:
            block.restore()


def pack_groups(transformer):
    size = PackedBlock(transformer.blocks[0]).size
    scratch = torch.empty(size, dtype=torch.bfloat16, device="cpu", pin_memory=True)
    for leader in transformer.blocks[::4]:
        group = leader._diffusers_hook.get_hook("group_offloading").group
        packed = PackedGroup(group, scratch)
        group._onload_from_memory = packed.load
        group._offload_to_memory = packed.unload
