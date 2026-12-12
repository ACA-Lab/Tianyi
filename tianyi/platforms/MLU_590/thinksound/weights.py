"""ThinkSound Light and its two feature encoders."""

import os
from functools import cache
from pathlib import Path

from huggingface_hub import snapshot_download


def checkpoints():
    return Path(
        snapshot_download(
            "FunAudioLLM/ThinkSound",
            revision="7f152d1a088f91b21307337060216f0dec8d4a8f",
            allow_patterns=[
                "thinksound_light.ckpt",
                "vae.ckpt",
                "synchformer_state_dict.pth",
            ],
        )
    )


@cache
def metaclip():
    return snapshot_download(
        "facebook/metaclip-h14-fullcc2.5b",
        revision="ff60fc0029c2f7f7010c9a5b4869163e79903c08",
        local_dir=Path(os.environ["HF_HOME"]) / "thinksound/metaclip",
        allow_patterns=[
            "config.json",
            "merges.txt",
            "model.safetensors",
            "preprocessor_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    )


def t5():
    return snapshot_download(
        "google/t5-v1_1-xl",
        revision="e827710dfd12562d3ef5ea28853b2d0b31859bc6",
        local_dir=Path(os.environ["HF_HOME"]) / "thinksound/t5",
        allow_patterns=[
            "config.json",
            "pytorch_model.bin",
            "special_tokens_map.json",
            "spiece.model",
            "tokenizer_config.json",
        ],
    )
