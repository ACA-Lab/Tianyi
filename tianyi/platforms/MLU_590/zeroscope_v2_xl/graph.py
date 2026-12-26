"""Replay single-token feed-forward calls in the two largest spatial maps."""

import torch
from diffusers.models.attention import BasicTransformerBlock


class SpatialFeedForward(torch.nn.Module):
    def __init__(self, ff):
        super().__init__()
        self.ff = ff
        self.clear()

    def clear(self):
        self.graph = None
        self.inputs = None
        self.outputs = None

    def tokens(self, x):
        return torch.cat(
            [self.ff(token) for token in x.chunk(x.shape[1], dim=1)], dim=1
        )

    def capture(self, x):
        width = 32 if x.shape[1] % 32 == 0 else 16
        # Preserve the row stride of the original one-token slices.
        self.inputs = torch.empty_strided(
            (x.shape[0], width, x.shape[2]), x.stride(), dtype=x.dtype, device=x.device
        )
        self.inputs.copy_(x[:, :width])
        stream = torch.mlu.Stream()
        stream.wait_stream(torch.mlu.current_stream())
        with torch.mlu.stream(stream):
            for _ in range(2):
                self.tokens(self.inputs)
            stream.synchronize()
        torch.mlu.current_stream().wait_stream(stream)
        self.graph = torch.mlu.MLUGraph()
        with torch.mlu.graph(self.graph, stream=stream):
            self.outputs = self.tokens(self.inputs)

    def forward(self, x):
        if self.graph is None:
            self.capture(x)
        width = self.inputs.shape[1]
        result = torch.empty_like(x)
        for start in range(0, x.shape[1], width):
            self.inputs.copy_(x[:, start : start + width])
            self.graph.replay()
            result[:, start : start + width].copy_(self.outputs)
        return result


def spatial_layers(unet):
    layers = []
    for name, block in unet.named_modules():
        if not isinstance(block, BasicTransformerBlock) or ".attentions." not in name:
            continue
        if block.norm1.normalized_shape[0] in (320, 640):
            block.set_chunk_feed_forward(None, dim=1)
            block.ff = SpatialFeedForward(block.ff)
            layers.append(block.ff)
    return layers
