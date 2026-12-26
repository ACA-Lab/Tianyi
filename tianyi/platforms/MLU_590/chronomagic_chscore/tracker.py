"""CoTracker 2 reductions for eight-frame windows and a 30 by 30 point grid."""

from functools import partial

import torch
import torch.nn.functional as F
from cotracker.models.core.cotracker.blocks import CorrBlock

from ..ernie_image_q4_k_m.arithmetic import exp
from .kernels import convolution, correlate, linear, residual
from .normalization import gelu, gelu_tanh, group_norm, instance, layer_norm


def product(x, weight, parts=1):
    # The temporal heads split each dot product in half. The flow head uses thirds.
    outputs = []
    for inputs, weights in zip(
        x.chunk(parts, -1), weight.chunk(parts, -2), strict=True
    ):
        out = x.new_zeros((*x.shape[:-1], weight.size(-1)))
        for i in range(inputs.size(-1)):
            torch.addcmul(out, inputs[..., i, None], weights[..., i, None, :], out=out)
        outputs.append(out)
    return sum(outputs)


def probabilities(logits):
    width = logits.size(-1)
    scores = exp(logits - logits.amax(-1, keepdim=True))
    if width == 8:
        total = scores
    else:
        # Sum each lane first, then reduce the 32 lane sums in pairs.
        lanes = F.pad(scores, (0, (-width) % 32)).reshape(*scores.shape[:-1], -1, 32)
        total = sum(lanes.unbind(-2))
    while total.size(-1) > 1:
        total = sum(total.chunk(2, -1))
    return scores / total


def attention(layer, parts, x, context=None, attn_bias=None):
    q = layer.to_q(x)
    k, v = layer.to_kv(x if context is None else context).chunk(2, -1)
    q, k, v = [t.cpu().reshape(len(x), -1, 8, 48).transpose(1, 2) for t in (q, k, v)]
    logits = product(q, k.transpose(-2, -1), parts) * layer.scale
    if attn_bias is not None:
        logits = logits + attn_bias.cpu()
    out = product(probabilities(logits), v, parts)
    return layer.to_out(out.transpose(1, 2).reshape_as(x).to(x.device))


def activation(x):
    chunks = x.cpu().reshape(-1, 1536).split(256)
    return torch.cat([gelu_tanh(t) for t in chunks]).reshape_as(x).to(x.device)


def project(layer):
    weight = layer.weight.detach().cpu().T.contiguous()
    bias = layer.bias.detach().cpu().contiguous()
    layer.forward = partial(linear, weight=weight, bias=bias)


def adapt_block(block, temporal=False):
    if hasattr(block, "cross_attn"):
        attn = block.cross_attn
        norm = block.norm_context
        w, b = norm.weight.detach().cpu(), norm.bias.detach().cpu()
        norm.forward = lambda x: torch.addcmul(b, layer_norm(x.cpu(), 1e-5), w).to(
            x.device
        )
    else:
        attn = block.attn
    block.norm1.forward = layer_norm
    block.norm2.forward = layer_norm
    for layer in (attn.to_q, attn.to_kv, attn.to_out, block.mlp.fc1, block.mlp.fc2):
        project(layer)
    block.mlp.act.forward = activation
    attn.forward = partial(attention, attn, 2 if temporal else 1)


def set_tracks(block, targets):
    block.track = targets.cpu()


def sample_correlation(block, coords):
    if not hasattr(block, "maps"):
        block.maps = [block.fmaps_pyramid[0].cpu()]
        for _ in range(3):
            pooled = F.avg_pool2d(block.maps[-1].flatten(0, 1), 2, stride=2)
            block.maps.append(pooled.unsqueeze(0))
    xy = coords.cpu()
    features = [correlate(f, block.track, xy, i) for i, f in enumerate(block.maps)]
    grid = torch.cat(features, -1).permute(0, 2, 1, 3).contiguous()
    return grid.flatten(0, 1).to(coords.device)


def update_projection(layer, parts):
    weight = layer.weight.detach().cpu().T.contiguous()
    bias = layer.bias.detach().cpu()
    layer.forward = lambda x: (product(x.cpu(), weight, parts) + bias).to(x.device)


def adapt_tracker(tracker):
    model = tracker.model
    for name, layer in model.fnet.named_modules():
        if isinstance(layer, torch.nn.InstanceNorm2d):
            layer.forward = lambda x, eps=layer.eps: instance(
                x.cpu().contiguous(), eps
            ).to(x.device)
        elif isinstance(layer, torch.nn.Conv2d):
            if name.endswith("downsample.0"):
                layer._conv_forward = residual
            else:
                layer._conv_forward = partial(convolution, stride=layer.stride[0])

    CorrBlock.corr = set_tracks
    CorrBlock.sample = sample_correlation
    update = model.updateformer
    project(update.input_transform)
    for layer in update.time_blocks:
        adapt_block(layer, temporal=True)
    for layers in (
        update.space_virtual2point_blocks,
        update.space_virtual_blocks,
        update.space_point2virtual_blocks,
    ):
        for layer in layers:
            adapt_block(layer)

    norm = model.norm
    norm.forward = partial(
        group_norm, w=norm.weight.detach().cpu(), b=norm.bias.detach().cpu()
    )
    update_projection(update.flow_head, 3)
    update_projection(model.track_feat_updater[0], 1)
    model.track_feat_updater[1].forward = lambda x: gelu(x.cpu()).to(x.device)

    # The visibility threshold is applied after a 16-lane reduction.
    head = model.vis_predictor[0]
    weight = head.weight.detach().cpu().view(8, 16)
    bias = head.bias.detach().cpu()

    def visibility(x):
        inputs = x.detach().cpu().reshape(-1, 8, 16)
        lanes = inputs.new_zeros((len(inputs), 16))
        for i in range(8):
            lanes.addcmul_(inputs[:, i], weight[i])
        return (sum(lanes.unbind(1)) + bias).reshape(*x.shape[:-1], 1).to(x.device)

    head.forward = visibility
