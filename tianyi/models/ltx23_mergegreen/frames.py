"""Decode RGB frames without changing their time base."""

import json
import subprocess

import numpy as np

FRAME_COUNT = 97
MASK = slice(16, 81)


def video_stream(path):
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
        "ffmpeg",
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


def select_frames(path, indices):
    stream = video_stream(path)
    unique = sorted(set(indices))
    select = "+".join(f"eq(n\\,{i})" for i in unique)
    frames = decode_frames(path, stream["width"], stream["height"], f"select={select}")
    return zip(unique, frames, strict=True)
