from types import MethodType

import torch.nn.functional as F

from tianyi.platforms.Ascend_910B.wan21_fun import main


def project(layer, inputs):
    # Round each partial sum to BF16 at the A100 UMT5 reduction boundaries.
    weight = layer.weight
    step = 1408 if weight.shape == (4096, 4096) else 3456
    total = None
    for start in range(0, weight.shape[1], step):
        cols = slice(start, start + step)
        part = F.linear(inputs[..., cols].float(), weight[:, cols].float())
        total = (part if total is None else part + total.float()).bfloat16()
    return total


def split_projections(pipe):
    for block in pipe.text_encoder.blocks:
        attn = block.attn
        for layer in (attn.q, attn.k, attn.v, attn.o, block.ffn.fc2):
            layer.forward = MethodType(project, layer)


if __name__ == "__main__":
    main("wan21_fun_1_3b_control", prepare=split_projections)
