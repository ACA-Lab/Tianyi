"""Generate Animov 0.1.1 clips on MetaX C500."""

import os
from pathlib import Path

import numpy as np
from PIL import Image

from tianyi.models.animov_0_1_1 import infer
from tianyi.models.ltxv_webp import encode_rgb_h264
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MUXI_C500.humo_1_7b.noise import match_initial_noise


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # Eager CLIP attention keeps the causal mask on C500.
    pipe.text_encoder.config._attn_implementation = "eager"
    prepare = pipe.prepare_latents

    def prepare_latents(
        batch_size,
        channels,
        frames,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        noise = prepare(
            batch_size,
            channels,
            frames,
            height,
            width,
            dtype,
            device,
            generator,
            latents,
        )
        if latents is None:
            match_initial_noise(noise, generator, dtype=dtype)
        return noise

    pipe.prepare_latents = prepare_latents
    return pipe


def save_video(frames, output, fps):
    pixels = np.rint(np.clip(frames, 0, 1) * 255).astype(np.uint8)
    images = [Image.fromarray(frame) for frame in pixels]
    encode_rgb_h264(
        images,
        images[0].size,
        output,
        fps=fps,
        crf=23,
        faststart=True,
        ffmpeg="/opt/maca/ffmpeg/bin/ffmpeg",
    )


if __name__ == "__main__":
    os.environ["LD_LIBRARY_PATH"] += (
        ":/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib"
    )
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=save_video,
    )
