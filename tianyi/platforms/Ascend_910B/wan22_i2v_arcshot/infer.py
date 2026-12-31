"""Run Wan2.2 Arcshot with the CPU noise stream used by ComfyUI on A100."""

from functools import partial

import imageio_ffmpeg
import torch

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32


@torch.inference_mode()
def main():
    use_fp32()
    from tianyi.models.wan22_i2v_arcshot import infer

    infer.encode_webp_h264 = partial(
        infer.encode_webp_h264, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    )
    with cpu_generator():
        infer.main()


if __name__ == "__main__":
    main()
