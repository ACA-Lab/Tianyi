"""Match MoviiGen's A100 BF16 projection and attention accumulation order."""

import math
from ctypes import c_float

import numpy as np
import torch
import torch.nn.functional as F

from tianyi.platforms.MUXI_C500._matmul import matmul
from tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.rounding import adjust, inverse
from tianyi.platforms.MUXI_C500.wan_alpha_native.projections import project_patches

SCALE = c_float(c_float(128**-0.5).value * c_float(math.log2(math.e)).value).value


def install(model):
    cache = {}

    def text_projection(layer, args, output):
        key = args[0].detach().cpu().view(torch.uint8).numpy().tobytes()
        if key not in cache:
            if len(cache) == 2:
                cache.clear()
            cache[key] = project_text(layer, args, output).cpu()
        return cache[key].to(output)

    model.text_embedding.register_forward_hook(text_projection)
    model.patch_embedding.register_forward_hook(project_patches)


def project_text(layer, args, output):
    # Project the padding vector once and restore its repetitions after the MLP.
    inputs = args[0][0].cpu()
    length = int(inputs.ne(0).any(-1).nonzero()[-1]) + 1
    x = inputs[: length + 1]
    for index in (0, 2):
        linear = layer[index]
        x = (matmul(x, linear.weight.T) + linear.bias.cpu().float()).bfloat16()
        if index == 0:
            x = F.gelu(x, approximate="tanh")
    padding = x[-1:].expand(len(inputs) - length, -1)
    return torch.cat([x[:length], padding]).unsqueeze(0).to(output)


def exp2(x):
    values = x.numpy()
    result = np.exp2(values.astype(np.float64)).astype(np.float32)
    return torch.from_numpy(
        adjust(result, values, "ex2", -26, (values <= -(2**-26)) & (values >= -125))
    )


def attention_heads(q, k, v):
    output = maximum = denominator = None
    for start in reversed(range(0, k.size(1), 64)):
        keys, values = k[:, start : start + 64], v[:, start : start + 64]
        length = keys.size(1)
        padded = F.pad(keys, (0, 0, 0, -length % 16))
        scores = matmul(q, padded.transpose(1, 2))[..., :length]
        high = scores.amax(-1, keepdim=True)
        if maximum is not None:
            high = torch.maximum(high, maximum)
            factor = exp2(SCALE * (maximum - high))
            output = output * factor
        maximum = high
        logits = torch.addcmul(-high * SCALE, scores, torch.full_like(high, SCALE))
        weights = exp2(logits)

        # FlashAttention reduces four lanes and folds the last tile into the first add.
        for i in range(0, length, 8):
            even = weights[..., i : i + 8 : 2]
            if denominator is None:
                denominator = even
            elif i == 0:
                denominator = (
                    denominator.double() * factor.double() + even.double()
                ).float()
            else:
                denominator = denominator + even
            denominator = denominator + weights[..., i + 1 : i + 8 : 2]
        output = matmul(weights.bfloat16(), values, accumulator=output)
    a, b, c, d = denominator.unbind(-1)
    reciprocal = torch.from_numpy(inverse(((a + c) + (b + d)).numpy()))
    return (output * reciprocal.unsqueeze(-1)).bfloat16()


# Each FSDP process executes one denoising step and one layer at a time.
step = layer = 0


def paired_attention(q, k, v, output):
    if step not in (4, 5, 6) or layer not in (17, 23):
        return output

    def heads(tensor):
        return (
            tensor.detach()
            .cpu()
            .reshape(-1, tensor.size(-2), 128)
            .transpose(0, 1)
            .contiguous()
        )

    q, k, v = map(heads, (q, k, v))
    chunks = [
        attention_heads(q[i : i + 4], k[i : i + 4], v[i : i + 4])
        for i in range(0, len(q), 4)
    ]
    return torch.cat(chunks).transpose(0, 1).reshape(output.shape).to(output)
