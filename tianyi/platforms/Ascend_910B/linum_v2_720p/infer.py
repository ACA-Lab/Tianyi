"""Generate 49-frame Linum-v2 clips on Ascend 910B."""

import torch

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise
from tianyi.platforms.Ascend_910B.wan import write_video


class LinumNoise:
    def __init__(self, device, seeds):
        self.draws = [PhiloxNoise(int(seed) % (1 << 32)) for seed in seeds]

    def randn(self, size, *, device, dtype):
        if size[0] != len(self.draws):
            raise ValueError("Linum requires one seed per clip")
        return torch.stack(
            [draw(size[1:], device=device, dtype=dtype) for draw in self.draws]
        )


def encode(path, frames, **kwargs):
    write_video(path, frames.to(torch.uint8), **kwargs)


if __name__ == "__main__":
    use_fp32()
    from linum_v2.models import text2video

    from tianyi.models.linum_v2_720p.infer import main

    text2video.StackedRandomGenerator = LinumNoise
    main(device="npu:0", writer=encode)
