"""Out-of-place normalization for the archived SparseNeuS checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F


class InPlaceABN(nn.BatchNorm3d):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__(num_features, eps=eps, momentum=momentum)

    def forward(self, inputs):
        momentum = self.momentum
        if self.training:
            self.num_batches_tracked.add_(1)
            if momentum is None:
                momentum = 1.0 / float(self.num_batches_tracked)
        # The published InPlaceABN checkpoint stores an unsigned scale parameter.
        weight = torch.abs(self.weight) + self.eps
        normalized = F.batch_norm(
            inputs,
            self.running_mean,
            self.running_var,
            weight,
            self.bias,
            self.training,
            momentum or 0.0,
            self.eps,
        )
        return F.leaky_relu(normalized, negative_slope=0.01)
