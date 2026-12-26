import torch


class RotaryEmbedding(torch.nn.Module):
    """Compute positional frequencies in FP64 on the CPU."""

    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, ids):
        return tuple(value.to(ids.device) for value in self.embedding(ids.cpu()))
