"""Extract Chinese Wav2Vec2 Base acoustic features on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def load():
    sys.modules["deepspeed"] = None
    from tianyi.models.chinese_wav2vec2_base import infer

    set_precision()
    torch.backends.cnnl.deterministic = True
    torch.backends.cnnl.benchmark = False
    torch.set_num_threads(4)
    return infer.load("mlu:0", use_safetensors=False, attn_implementation="sdpa")


def features(extractor, path):
    from tianyi.models.chinese_wav2vec2_base import infer

    return infer.features(
        extractor, path, "mlu:0", ffmpeg="/opt/tianyi/ffmpeg42/bin/ffmpeg"
    )


if __name__ == "__main__":
    sys.modules["deepspeed"] = None
    from tianyi.models.chinese_wav2vec2_base import infer

    infer.main(load, features)
