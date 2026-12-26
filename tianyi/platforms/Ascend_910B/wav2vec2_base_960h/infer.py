"""Transcribe 16 kHz speech with Wav2Vec2 on Ascend 910B."""

from functools import partial

import imageio_ffmpeg

from tianyi.models.wav2vec2_base_960h import infer
from tianyi.platforms.Ascend_910B.device import use_fp32

transcribe = partial(infer.transcribe, ffmpeg=imageio_ffmpeg.get_ffmpeg_exe())


def load():
    use_fp32()
    return infer.load(device="npu:0")


if __name__ == "__main__":
    infer.main(load, transcribe)
