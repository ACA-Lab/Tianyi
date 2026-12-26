"""Decode mono 16 kHz PCM for Wav2Vec2 speech models."""

import subprocess

import numpy as np


def read_audio(path, *, ffmpeg="/usr/bin/ffmpeg"):
    pcm = subprocess.check_output(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "-ar",
            "16000",
            "pipe:1",
        ]
    )
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
