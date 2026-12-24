"""Generate a 17-frame clip with Wan2.1-Fun-1.3B-Control on MLU590."""

import math
from pathlib import Path

import torch
from videox_fun.models import wan_transformer3d
from videox_fun.pipeline import pipeline_wan_fun_control

from tianyi.models.wan21_fun import generate
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan21_fun_pose_kernels import keep_position_math_on_cpu

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/wan21_fun_1_3b_control/config.json"
)


def initial_noise(shape, generator, device, dtype):
    samples, _ = normal_noise(generator.initial_seed(), math.prod(shape))
    samples += 0.0  # CUDA adds the mean before rounding to BF16, including signed zero.
    return torch.from_numpy(samples).reshape(shape).to(dtype).to(device)


def attention(q, k, v, *, k_lens, window_size=(-1, -1)):
    # The SDPA path uses the full key sequence for video, image and text.
    query = q.transpose(1, 2)
    keys = k.transpose(1, 2).flatten(0, 1).transpose(1, 2)
    values = v.transpose(1, 2).flatten(0, 1)
    scale = q.size(-1) ** -0.5
    blocks = []
    with torch.autocast(q.device.type, enabled=False):
        bias = q.new_zeros((1, 1, 1))
        for part in query.flatten(0, 1).split(512, dim=1):
            scores = torch.baddbmm(bias, part, keys, beta=0.0, alpha=scale)
            blocks.append(torch.bmm(scores.softmax(-1), values))
    output = torch.cat(blocks, dim=1).view(query.shape)
    return output.transpose(1, 2).contiguous()


if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    keep_position_math_on_cpu(wan_transformer3d)
    wan_transformer3d.attention = attention
    pipeline_wan_fun_control.randn_tensor = initial_noise
    generate(CONFIG, device="mlu:0", keep_rotary_on_cpu=True)
