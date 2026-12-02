"""Encode the ComfyUI WebP output used by the video evaluations."""

from PIL import Image, ImageSequence

from tianyi.models.video_diffusion import write_video


def encode_webp(files, output, *, fps=24):
    with Image.open(files[0]) as animation:
        write_video(ImageSequence.Iterator(animation), output, fps=fps)
