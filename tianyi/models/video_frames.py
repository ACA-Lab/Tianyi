"""Decode RGB frames without changing their time base."""

import json
import shutil
import subprocess

import numpy as np


def ffmpeg_executable():
    if path := shutil.which("ffmpeg"):
        return path
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def video_stream(path):
    if not shutil.which("ffprobe"):
        import av

        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            return {
                "width": stream.width,
                "height": stream.height,
                "avg_frame_rate": str(stream.average_rate),
                "r_frame_rate": str(stream.base_rate),
                "nb_frames": str(stream.frames),
            }

    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames",
        "-of",
        "json",
        str(path),
    ]
    return json.loads(subprocess.check_output(command))["streams"][0]


def decode_frames(path, width, height, filters):
    command = [
        ffmpeg_executable(),
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vf",
        filters,
        "-vsync",
        "0",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    frame_bytes = width * height * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        try:
            while raw := decoder.stdout.read(frame_bytes):
                yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            if decoder.wait():
                raise subprocess.CalledProcessError(decoder.returncode, command)
        finally:
            if decoder.poll() is None:
                decoder.kill()
