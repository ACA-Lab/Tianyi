"""Draw the Vec2Face identity and token mask from the same Philox stream."""

from itertools import count

import numpy as np
import torch

from tianyi.models.vec2face.infer import main
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block, philox_words


def draw(model, seed):
    # Block zero supplies the embedding. Ties in the mask trigger another draw.
    blocks = count(1)

    def mask_uniform(batch, length, device):
        words = philox_words(seed, np.arange(batch * length), next(blocks))[0]
        values = (words.astype(np.float32) + np.float32(0.5)) * np.float32(2**-32)
        values[values == 1] = 0
        return torch.from_numpy(values.reshape(batch, length)).to(device)

    model.mask_uniform = mask_uniform
    return torch.from_numpy(normal_block(seed, (1, 512), 0)).to(
        next(model.parameters()).device
    )


if __name__ == "__main__":
    use_fp32()
    torch.npu.config.allow_internal_format = False
    main(device="npu:0", draw=draw)
