"""FP16 reduction order for the SD 2.1 QR pipeline."""

from functools import partial

import torch
import torch.nn.functional as F


def conv_bias(conv, x, weight, bias):
    return conv(x, weight, None) + bias.view(1, -1, 1, 1)


def group_norm(layer, x):
    n, c = x.shape[:2]
    groups = layer.num_groups
    values = x.float().reshape(n, groups, -1)
    var, mean = torch.var_mean(values, dim=-1, correction=0, keepdim=True)
    mean = mean.half().float().unsqueeze(-1)
    inv = torch.rsqrt(var + layer.eps).half().float().unsqueeze(-1)
    scale = inv * layer.weight.float().reshape(1, groups, -1, 1)
    bias = layer.bias.float().reshape(1, groups, -1, 1) - mean * scale
    grouped = values.view(n, groups, c // groups, -1)
    result = torch.addcmul(bias, grouped, scale).half().view_as(x)
    if x.ndim == 4 and x.is_contiguous(memory_format=torch.channels_last):
        return result.contiguous(memory_format=torch.channels_last)
    return result


def three_part_linear(layer, width, x):
    # CLIP and the timestep projection round each partial product before summing.
    parts = zip(x.split(width, -1), layer.weight.split(width, 1), strict=True)
    a, b, c = (F.linear(chunk, weight).float() for chunk, weight in parts)
    return (a + b + c).half() + layer.bias


def feed_forward(layer, x):
    width = 640 if layer.in_features == 1280 else 896
    inputs = x.split(width, -1)
    weights = layer.weight.split(width, 1)
    total = F.linear(inputs[0], weights[0])
    for i in range(1, len(inputs)):
        bias = layer.bias.float() if i == len(inputs) - 1 else None
        part = F.linear(inputs[i].float(), weights[i].float(), bias)
        total = (part + total.float()).half()
    return total


def align_layers(pipe):
    for model in (pipe.vae, pipe.unet, pipe.controlnet):
        for layer in model.modules():
            if type(layer) is torch.nn.Conv2d and layer.bias is not None:
                layer._conv_forward = partial(conv_bias, layer._conv_forward)
            elif type(layer) is torch.nn.GroupNorm:
                layer.forward = partial(group_norm, layer)
    for model in (pipe.unet, pipe.controlnet):
        time = model.time_embedding.linear_1
        time.forward = partial(three_part_linear, time, 128)
        for name, layer in model.named_modules():
            if name.endswith(".ff.net.2") and layer.in_features in (1280, 2560):
                layer.forward = partial(feed_forward, layer)
    for block in pipe.text_encoder.text_model.encoder.layers:
        layer = block.mlp.fc2
        layer.forward = partial(three_part_linear, layer, 1408)


def text_attention(logits, value):
    # The causal kernel processes 64 tokens before the last 13 change the maximum.
    first, last = logits.split(64, dim=-1)
    start = first.amax(-1, keepdim=True)
    end = logits.amax(-1, keepdim=True)
    rescale = (start - end).exp()
    left = (first - start).exp()
    right = (last - end).exp()
    total = (left.half().float() @ value[:, :, :64].float()) * rescale
    total += right.half().float() @ value[:, :, 64:].float()
    norm = left.sum(-1, keepdim=True) * rescale + right.sum(-1, keepdim=True)
    return (total / norm).half()


def attention(original, query, key, value, *args, **kwargs):
    if key.size(-2) != 77:
        return original(query, key, value, *args, **kwargs)
    logits = query.float() @ key.float().transpose(-2, -1)
    logits.mul_(0.125)
    mask = kwargs.get("attn_mask")
    if mask is not None:
        return text_attention(logits.add_(mask.float()), value)
    weights = logits.sub_(logits.amax(-1, keepdim=True)).exp_()
    norm = weights.sum(-1, keepdim=True)
    return ((weights.half().float() @ value.float()) / norm).half()


def scaled(x, coefficient):
    return (x.float() * float(coefficient.half())).half()


def velocity_step(
    alphas, final_alpha, stride, model_output, timestep, sample, *, return_dict
):
    # DDIM with v-prediction and eta=0 rounds each coefficient to FP16.
    t = int(timestep)
    alpha = alphas[t]
    previous = alphas[t - stride] if t >= stride else final_alpha
    signal = alpha**0.5
    noise = (1 - alpha) ** 0.5
    clean = scaled(sample, signal) - scaled(model_output, noise)
    epsilon = scaled(model_output, signal) + scaled(sample, noise)
    result = scaled(clean, previous**0.5) + scaled(epsilon, (1 - previous) ** 0.5)
    if return_dict:
        from diffusers.schedulers.scheduling_ddim import DDIMSchedulerOutput

        return DDIMSchedulerOutput(prev_sample=result, pred_original_sample=clean)
    return (result,)
