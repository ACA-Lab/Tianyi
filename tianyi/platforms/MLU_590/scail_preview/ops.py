"""SCAIL projections and rotary embeddings for the reference, video and pose tokens."""

from functools import lru_cache

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.wan_rotary import phases
from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation


class FP32Linear(torch.nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight.float(), self.bias.float())


def initial_noise(native, seed):
    values, _ = normal_noise(seed, native.numel())
    # Match the zero mean added by the A100 FP32 normal transform.
    values += 0.0
    return torch.from_numpy(values).view_as(native).to(native.device)


def pool(component):
    channels = component.permute(0, 3, 1, 2)
    return F.avg_pool2d(channels, 2).permute(0, 2, 3, 1)


@lru_cache(maxsize=1)
def scail_phases(freqs, frames, height, width, shift_h, shift_w):
    # The reference occupies time zero. Pose tokens use a shifted spatial grid.
    video = phases(freqs, frames + 1, height, width)
    dim = freqs.shape[1]
    time, rows, cols = freqs.split([dim - 2 * (dim // 3), dim // 3, dim // 3], 1)
    pose = torch.cat(
        [
            time[1 : frames + 1, None, None].expand(frames, height, width, -1),
            rows[None, shift_h : shift_h + height, None].expand(
                frames, height, width, -1
            ),
            cols[None, None, shift_w : shift_w + width].expand(
                frames, height, width, -1
            ),
        ],
        dim=-1,
    )
    pose = torch.complex(pool(pose.real), pool(pose.imag))
    return torch.cat([video, pose.reshape(-1, 1, dim)])


rotate = streamed_rotation(fp32_output=True)


def rope_apply_scail(
    x, *, freqs, rope_T, rope_H, rope_W, global_rope_H, global_rope_W, **kwargs
):
    table = scail_phases(freqs, rope_T, rope_H, rope_W, global_rope_H, global_rope_W)
    return rotate(x.contiguous(), table, 4096)
