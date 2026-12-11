"""Encode ComfyUI frames for video evaluations."""

import subprocess

from PIL import Image, ImageSequence

from tianyi.models.video_diffusion import write_video


def encode_webp(files, output, *, fps=24):
    with Image.open(files[0]) as animation:
        write_video(ImageSequence.Iterator(animation), output, fps=fps)


def encode_webp_h264(
    files,
    output,
    *,
    fps,
    preset="medium",
    crf=18,
    faststart=False,
    ffmpeg="ffmpeg",
    pixel_format="yuv420p",
    threads=None,
):
    with Image.open(files[0]) as animation:
        encode_rgb_h264(
            ImageSequence.Iterator(animation),
            animation.size,
            output,
            fps=fps,
            preset=preset,
            crf=crf,
            faststart=faststart,
            ffmpeg=ffmpeg,
            pixel_format=pixel_format,
            threads=threads,
        )


def encode_rgb_h264(
    frames,
    size,
    output,
    *,
    fps,
    preset="medium",
    crf=18,
    faststart=False,
    ffmpeg="ffmpeg",
    pixel_format="yuv420p",
    threads=None,
):
    width, height = size
    command = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        pixel_format,
    ]
    if faststart:
        command.extend(["-movflags", "+faststart"])
    if threads is not None:
        command.extend(["-threads", str(threads)])
    command.append(str(output))
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as stream:
            for frame in frames:
                stream.write(frame.convert("RGB").tobytes())
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)
