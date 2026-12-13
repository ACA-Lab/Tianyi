"""Generate ModelScope clips with the Motion Consistency Model adapter on C500."""

from pathlib import Path
from types import MethodType

from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.motion_consistency_model import infer
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # Eager attention keeps later tokens out of the first CLIP token on C500.
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(CLIPAttention.forward, attention)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"))
