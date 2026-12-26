"""Generate FollowCam videos on one MetaX C500."""

from pathlib import Path

import torch
import torch.nn.functional as F

from tianyi.models.followcam_redmond_wan import infer
from tianyi.models.video_diffusion import run_cli


def project_patches(layer, inputs, _output):
    # Accumulate the high-noise projection in FP32, then round once to BF16.
    allow_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast("cuda", enabled=False):
            patches = F.conv3d(
                inputs[0].float(),
                layer.weight.float(),
                layer.bias.float(),
                layer.stride,
                layer.padding,
                layer.dilation,
                layer.groups,
            )
    finally:
        torch.backends.cudnn.allow_tf32 = allow_tf32

    output = torch.empty_like(
        patches, dtype=torch.bfloat16, memory_format=torch.contiguous_format
    )
    for start in range(0, patches.size(1), 256):
        channels = slice(start, start + 256)
        bits = patches[:, channels].cpu().contiguous().view(torch.int32)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
        output[:, channels].copy_(rounded.short().view(torch.bfloat16))
    return output


def load_pipeline(config):
    config["adapters"]["low"]["filename"] = (
        "[WAN2.2]Followcam_Redmond_low_noise.safetensors"
    )
    pipe = infer.load_pipeline(config)
    pipe.transformer.patch_embedding.register_forward_hook(project_patches)
    return pipe


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
