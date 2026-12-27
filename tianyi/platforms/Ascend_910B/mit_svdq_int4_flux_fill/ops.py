"""Accumulate the MIT SVDQuant INT4 dot products in 64-channel groups."""

import torch

from tianyi.platforms.Ascend_910B.nunchaku_031_flux1_dev import ops
from tianyi.platforms.Ascend_910B.nunchaku_flux_kontext.ops import (
    Modulation as Modulation,
)


class Projection(ops.Projection):
    def load_weight(self, codes, scales, device):
        groups = codes.view(codes.size(0), -1, 64)
        self.weight = groups.permute(1, 2, 0).contiguous().bfloat16().to(device)
        self.scales = scales.T[:, None, :].contiguous().bfloat16().to(device)

    def project(self, codes, scales):
        inputs = codes.bfloat16().transpose(0, 1).contiguous()
        steps = scales.bfloat16().transpose(0, 1).contiguous()
        output = inputs.new_zeros((len(codes), self.weight.size(-1)))
        # Bound the temporary buffers to eight groups. Each addition rounds to BF16.
        for start in range(0, len(inputs), 8):
            group = slice(start, start + 8)
            dots = torch.bmm(inputs[group], self.weight[group])
            factors = steps[group] * self.scales[group]
            for index in range(len(dots)):
                output.addcmul_(dots[index], factors[index])
            del dots, factors
        return output.float()
