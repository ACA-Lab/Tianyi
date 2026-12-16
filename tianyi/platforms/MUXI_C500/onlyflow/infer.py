"""Transfer motion with OnlyFlow on MetaX C500."""

from contextlib import ExitStack, contextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from onlyflow.models import attention_processor
from torch.nn.attention import SDPBackend, sdpa_kernel

from tianyi.models.onlyflow import flow, infer

# Keep the five RAFT projections that used full FP32 in the C500 run.
FP32_PROJECTIONS = {
    "context_encoder.layer2.0.downsample.0",
    "context_encoder.layer3.0.downsample.0",
    "feature_encoder.layer2.0.downsample.0",
    "feature_encoder.layer3.0.downsample.0",
    "update_block.motion_encoder.convflow1.0",
}


def tf32(x):
    # Discard 13 mantissa bits with round-to-nearest-even.
    bits = x.contiguous().view(torch.int32)
    return ((bits + 4095 + ((bits >> 13) & 1)) & -8192).view(torch.float32)


def source_conv(layer, x):
    return F.conv2d(
        tf32(x),
        tf32(layer.weight),
        layer.bias,
        layer.stride,
        layer.padding,
        layer.dilation,
        layer.groups,
    )


def extract_flow(raft, frames):
    # The 41-frame source conditions generation. Score the 40 output frames
    # with the original RAFT convolutions.
    if len(frames) == flow.FRAMES:
        return flow.extract_flow(raft, frames)
    with ExitStack() as stack:
        for name, layer in raft.named_modules():
            if isinstance(layer, torch.nn.Conv2d) and name not in FP32_PROJECTIONS:
                stack.enter_context(
                    patch.object(layer, "forward", partial(source_conv, layer))
                )
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            return flow.extract_flow(raft, frames)


@contextmanager
def motion_inputs(module):
    resize = partial(flow.Resize, antialias=True)
    with (
        patch.object(flow, "Resize", resize),
        patch.object(module, "extract_flow", extract_flow),
    ):
        yield


def flow_attention(query, key, value, attn_mask=None, **kwargs):
    if attn_mask is not None and attn_mask.is_floating_point():
        attn_mask = attn_mask.float()
    with sdpa_kernel(SDPBackend.MATH):
        output = F.scaled_dot_product_attention(
            query.float(), key.float(), value.float(), attn_mask=attn_mask, **kwargs
        )
    return output.to(query.dtype)


if __name__ == "__main__":
    ops = SimpleNamespace(scaled_dot_product_attention=flow_attention)
    with motion_inputs(infer), patch.object(attention_processor, "F", ops):
        infer.main()
