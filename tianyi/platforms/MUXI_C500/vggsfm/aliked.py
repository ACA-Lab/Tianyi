"""Match the A100 reduction order in ALIKED's first convolution."""

from functools import partial

import torch
import torch.nn.functional as F
from lightglue import ALIKED as BaseALIKED


def input_conv(layer, x):
    # The A100 demo disables cuDNN. Its 27 FP16 products accumulate in order.
    with torch.autocast("cuda", enabled=False):
        patches = F.unfold(x.half().float(), 3, padding=1)
        weights = layer.weight.half().float().flatten(1)
        output = patches.new_zeros(x.size(0), weights.size(0), patches.size(-1))
        for pixels, coeff in zip(patches.unbind(1), weights.unbind(1)):
            output.addcmul_(pixels[:, None], coeff[:, None])
        return output.half().view(x.size(0), weights.size(0), *x.shape[-2:])


class ALIKED(BaseALIKED):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        layer = self.block1.conv1
        layer.forward = partial(input_conv, layer)
