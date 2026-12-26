"""Upscale a video with the standalone SeedVR2 7B pipeline on MLU590."""

from tianyi.models.seedvr2_comfy import infer
from tianyi.platforms.MLU_590.seedvr2_comfy_runtime import run_cli


def upscale_video(video, output, *, resolution, seed):
    run_cli(infer.video_args(video, output, resolution=resolution, seed=seed))
    return output / video.stem


if __name__ == "__main__":
    infer.main(upscale_video)
