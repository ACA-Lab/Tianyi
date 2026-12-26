"""CoTracker feature extraction and trajectory sampling on C500."""

import ctypes
from functools import partial
from unittest.mock import patch

import torch
import torch.nn.functional as F
from cotracker.models.core.cotracker.blocks import CorrBlock
from cotracker.predictor import sample_trajectories_with_ref

from tianyi.platforms.MUXI_C500.monetico.sampling import cpu_sampler

ops = ctypes.CDLL("/opt/tianyi/anidoc/tracking.so")


def run(kernel, inputs, output, *sizes):
    if not output.is_cuda or any(
        t.dtype != torch.float32 or t.device != output.device for t in inputs
    ):
        raise ValueError("AniDoc tracking kernels require FP32 inputs on one C500")
    tensors = [t.contiguous() for t in inputs]
    status = kernel(
        *(ctypes.c_void_p(t.data_ptr()) for t in tensors),
        ctypes.c_void_p(output.data_ptr()),
        *sizes,
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
    )
    if status:
        raise RuntimeError(f"MACA kernel {kernel.__name__} failed with status {status}")
    return output


def first_conv(layer, x):
    batch, channels, height, width = x.shape
    if batch != 1 or (channels, *layer.weight.shape) not in (
        (1, 64, 1, 3, 3),
        (3, 64, 3, 7, 7),
    ):
        raise ValueError("Expected a single SuperPoint or line-art input")
    if channels == 1:
        x = F.pad(x, (1, 1, 1, 1))
    else:
        height -= 6
        width -= 6
    out = x.new_empty((1, 64, height, width))
    run(ops.first_conv, (x, layer.weight), out, channels, height, width)
    if layer.bias is not None:
        out.add_(layer.bias[:, None, None])
    return out


def correlation(block, targets):
    batch, frames, points, channels = targets.shape
    if channels != 128 or block.C != channels or block.multiple_track_feats:
        raise ValueError("Expected 128-channel CoTracker features")
    block.corrs_pyramid = []
    for maps in block.fmaps_pyramid:
        if maps.shape[:3] != (batch, frames, channels):
            raise ValueError("Feature maps and tracks have different dimensions")
        height, width = maps.shape[-2:]
        out = targets.new_empty((batch, frames, points, height, width))
        run(ops.correlation, (targets, maps), out, points, height * width, out.numel())
        block.corrs_pyramid.append(out)


def projection(layer, four_lanes, x):
    if x.shape[-1] != layer.in_features:
        raise ValueError("Unexpected CoTracker projection width")
    out = x.new_empty((*x.shape[:-1], layer.out_features))
    return run(
        ops.projection,
        (x, layer.weight, layer.bias),
        out,
        x.numel() // layer.in_features,
        layer.out_features,
        layer.in_features,
        four_lanes,
    )


def configure(tracker, detector, extractor):
    for layer in (detector.model.model0[1], extractor.conv1a):
        layer.forward = partial(first_conv, layer)
    CorrBlock.corr = correlation
    model = tracker.model
    update = model.updateformer
    layers = [model.track_feat_updater[0], update.input_transform]
    for block in update.time_blocks:
        attn = block.attn
        layers.extend((attn.to_q, attn.to_kv, attn.to_out, block.mlp.fc2))
        block.mlp.fc1.forward = partial(projection, block.mlp.fc1, False)
    for layer in layers:
        layer.forward = partial(projection, layer, True)


def sample_tracks(*args, **kwargs):
    def draw(probabilities, num_samples, replacement=False):
        # Continue from CoTracker's CPU RNG state with PyTorch 2.6 sampling.
        with cpu_sampler() as sampler:
            indices = sampler.multinomial(
                probabilities.unsqueeze(0), num_samples, torch.default_generator
            )
        return indices[0]

    with patch.object(torch, "multinomial", draw):
        return sample_trajectories_with_ref(*args, **kwargs)
