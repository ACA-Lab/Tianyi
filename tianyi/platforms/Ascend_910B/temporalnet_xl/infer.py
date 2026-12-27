"""Edit video frames with TemporalNet XL and Canny on Ascend 910B."""

import av
import imageio_ffmpeg
import torch

from tianyi.models.temporalnet_xl import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sdxl import use_exact_geglu


def load_pipeline(config):
    pipe = infer.load_pipeline(config, device="npu:0")
    use_exact_geglu(pipe.unet)
    use_exact_geglu(pipe.controlnet)
    return pipe


def edit_video(pipe, config, video, *args):
    with av.open(str(video)) as movie:
        fps = str(movie.streams.video[0].base_rate)
    infer.edit_video(
        pipe, config, video, *args, fps=fps, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    )


if __name__ == "__main__":
    use_fp32()
    torch.set_num_threads(4)
    with cpu_generator():
        infer.main(loader=load_pipeline, edit=edit_video)
