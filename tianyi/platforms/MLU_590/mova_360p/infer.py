"""Run MOVA's audio and video denoisers on one MLU590."""

import json
import sys
from functools import wraps
from pathlib import Path

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.nn import functional as F

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.mova_360p.offload import cache_video_weights
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation


def fp32_forward(layer):
    forward = layer.forward

    @wraps(forward)
    def apply(x, *args, **kwargs):
        if x.dtype == layer.weight.dtype:
            return forward(x, *args, **kwargs)
        if (
            args
            or kwargs
            or x.dtype != torch.float32
            or layer.weight.dtype != torch.bfloat16
        ):
            raise ValueError("Expected FP32 activations and BF16 MOVA weights")

        # Keep the offloaded weights in BF16 between calls.
        weight = layer.weight.float()
        bias = layer.bias.float() if layer.bias is not None else None
        if isinstance(layer, nn.Linear):
            return F.linear(x, weight, bias)
        if isinstance(layer, nn.Conv1d):
            return layer._conv_forward(x, weight, bias)
        return F.conv_transpose1d(
            x,
            weight,
            bias,
            layer.stride,
            layer.padding,
            layer.output_padding,
            layer.groups,
            layer.dilation,
        )

    return apply


def load_pipeline(checkpoint, device):
    from mova.diffusion.pipelines.pipeline_mova import MOVA

    pipe = MOVA.from_pretrained(
        checkpoint, torch_dtype=torch.bfloat16, local_files_only=True
    )
    regions = [pipe.audio_vae]
    for model in (pipe.video_dit, pipe.video_dit_2, pipe.audio_dit):
        regions.extend((model.time_embedding, model.time_projection))
    for region in regions:
        for layer in region.modules():
            if isinstance(layer, (nn.Linear, nn.Conv1d, nn.ConvTranspose1d)):
                layer.forward = fp32_forward(layer)

    pipe.enable_group_offload(
        onload_device=device,
        offload_device=torch.device("cpu"),
        offload_type="leaf_level",
        use_stream=True,
        low_cpu_mem_usage=True,
    )
    cache_video_weights(pipe)
    return pipe


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    sys.modules["xformers"] = None
    sys.modules["transformer_engine"] = None
    from mova.diffusion.models import wan_video_dit

    from tianyi.models.mova_360p import infer

    rotate = streamed_rotation()
    original = wan_video_dit.rope_apply_head_dim

    def rotate_video(x, freqs, head_dim):
        if x.shape[1] < 2048:
            return original(x, freqs, head_dim)
        heads = x.shape[-1] // head_dim
        values = x.view(*x.shape[:2], heads, head_dim)
        return rotate(values, freqs, 32768 // heads).flatten(2)

    wan_video_dit.rope_apply_head_dim = rotate_video

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(**config["checkpoint"])
    device = torch.device("mlu", 0)
    torch.mlu.set_device(device)
    set_precision()
    dist.init_process_group(
        "cncl",
        rank=0,
        world_size=1,
        init_method="file:///tmp/mova-rank0",
        device_id=device,
    )
    try:
        mesh = DeviceMesh("mlu", [[0]], mesh_dim_names=("dp", "cp"))["cp"]
        torch.manual_seed(42)
        pipe = load_pipeline(checkpoint, device)
        for request in requests:
            infer.generate(pipe, mesh, request, config["sampling"])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
