"""Transcribe English speech on MLU590 with Wav2Vec2 Base 960h."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def load():
    sys.modules["deepspeed"] = None
    from tianyi.models.wav2vec2_base_960h import infer

    set_precision()
    torch.backends.cnnl.deterministic = False
    torch.backends.cnnl.benchmark = False
    torch.set_num_threads(4)
    return infer.load("mlu:0", use_safetensors=True, attn_implementation="sdpa")


def transcribe(processor, model, path):
    from tianyi.models.wav2vec2_base_960h import infer

    return infer.transcribe(
        processor, model, path, ffmpeg="/opt/tianyi/ffmpeg42/bin/ffmpeg"
    )


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    from tianyi.models.wav2vec2_base_960h import infer

    infer.main(load, transcribe)
