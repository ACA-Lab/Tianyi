"""Match BF16 rounding in the 24-layer T5 encoder used by Allegro and FLUX."""

import ctypes
import math
from functools import lru_cache

import torch
from transformers.modeling_outputs import BaseModelOutput
from transformers.models.t5.modeling_t5 import T5Attention

from tianyi.platforms.MLU_590.ernie_image_q4_k_m.arithmetic import exp


@lru_cache(maxsize=1)
def projection_kernel():
    kernel = ctypes.CDLL("/opt/tianyi/imgedit/vision.so").project
    kernel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3
    kernel.restype = None
    return kernel


def matmul(x, weight):
    rows, inner = x.shape
    width = weight.shape[1]
    if inner != weight.shape[0] or inner % 8 or width % 8:
        raise ValueError(
            "T5 projections require matching dimensions in groups of eight"
        )
    x = x.to(device="cpu", dtype=torch.float32).contiguous()
    weight = weight.to(device="cpu", dtype=torch.float32).contiguous()
    output = torch.zeros(rows, width, device="cpu", dtype=torch.float32)
    projection_kernel()(
        inner, width, rows, x.data_ptr(), weight.data_ptr(), output.data_ptr()
    )
    return output


def batch_matmul(x, weight):
    return torch.stack([matmul(a, b) for a, b in zip(x, weight, strict=True)])


def project(x, weight, chunk=None):
    # Repeated padding tokens have identical projections.
    rows, indices = torch.unique(x.float(), dim=0, return_inverse=True)
    weight = weight.detach().cpu().T
    chunk = chunk or rows.size(1)
    total = 0
    for start in range(0, rows.size(1), chunk):
        partial = matmul(rows[:, start : start + chunk], weight[start : start + chunk])
        total = (total + partial).bfloat16()
    return total[indices]


def softmax(scores):
    values = exp(scores - scores.amax(-1, keepdim=True))
    # Accumulate each lane in order before the five pairwise reductions.
    lanes = values.unflatten(-1, (-1, 32)).unbind(-2)
    total = lanes[0]
    for lane in lanes[1:]:
        total = total + lane
    for stride in (16, 8, 4, 2, 1):
        total = total[..., stride:] + total[..., :stride]
    return values / total


def norm(x, layer):
    scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    return (x.float() * scale).bfloat16() * layer.weight.detach().cpu()


def attention(x, layer, mask, bias, normalize, chunk):
    states = normalize(x, layer.layer_norm)
    attn = layer.SelfAttention
    # For 512 tokens, A100 rounds the partial sums after 1408, 2816 and 4096 channels.
    q, k, v = (
        project(states, linear.weight, chunk).view(-1, 64, 64).transpose(0, 1)
        for linear in (attn.q, attn.k, attn.v)
    )
    scores = batch_matmul(q, k.transpose(1, 2)).bfloat16() + bias
    if mask is not None:
        scores[:, :, mask == 0] = torch.finfo(torch.bfloat16).min
    probs = softmax(scores.float()).bfloat16()
    values = batch_matmul(probs, v).bfloat16().transpose(0, 1).reshape(-1, 4096)
    return x + project(values, attn.o.weight, chunk)


def feed_forward(x, layer, normalize):
    states = normalize(x, layer.layer_norm)
    dense = layer.DenseReluDense
    a = project(states, dense.wi_0.weight)
    b = project(states, dense.wi_1.weight)
    gelu = (
        0.5 * a * (1 + torch.tanh(math.sqrt(2 / math.pi) * (a + 0.044715 * a.pow(3))))
    )
    return x + project(gelu * b, dense.wo.weight, 3456)


def install(model, *, length=512, normalize=norm, attention_chunk=1408):
    positions = torch.arange(length, device="cpu")
    buckets = T5Attention._relative_position_bucket(
        positions[None, :] - positions[:, None], True, 32, 128
    )

    def forward(input_ids, attention_mask=None, output_hidden_states=False):
        if input_ids.shape != (1, length) or output_hidden_states:
            raise ValueError(
                f"Expected one caption padded to {length} tokens and final states only"
            )
        x = model.shared(input_ids)[0].cpu()
        mask = None if attention_mask is None else attention_mask[0].cpu()
        blocks = model.encoder.block
        relative = blocks[0].layer[0].SelfAttention.relative_attention_bias
        bias = relative.weight.detach().cpu()[buckets].permute(2, 0, 1)
        for block in blocks:
            x = attention(x, block.layer[0], mask, bias, normalize, attention_chunk)
            x = feed_forward(x, block.layer[1], normalize)
        x = normalize(x, model.encoder.final_layer_norm)
        return BaseModelOutput(last_hidden_state=x.unsqueeze(0).to(input_ids.device))

    model.forward = forward
