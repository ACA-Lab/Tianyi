"""Encode the ComfyUI WebP output used by the video evaluations."""

import subprocess

from PIL import Image, ImageSequence

from tianyi.models.video_diffusion import write_video


def encode_webp(files, output, *, fps=24):
    with Image.open(files[0]) as animation:
        write_video(ImageSequence.Iterator(animation), output, fps=fps)


def encode_webp_h264(
    files, output, *, fps, preset="medium", crf=18, faststart=False, ffmpeg="ffmpeg"
):
    with Image.open(files[0]) as animation:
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
            f"{animation.width}x{animation.height}",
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
            "yuv420p",
        ]
        if faststart:
            command.extend(["-movflags", "+faststart"])
        command.append(str(output))
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            with encoder.stdin as stream:
                for frame in ImageSequence.Iterator(animation):
                    stream.write(frame.convert("RGB").tobytes())
            if encoder.wait():
                raise subprocess.CalledProcessError(encoder.returncode, command)
