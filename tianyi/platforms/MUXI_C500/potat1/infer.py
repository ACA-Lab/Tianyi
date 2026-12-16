"""Generate Potat1 videos with causal CLIP attention on C500."""

import os
from pathlib import Path
from types import MethodType

from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.potat1 import infer


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # Eager CLIP attention keeps later tokens out of the first token's state.
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(CLIPAttention.forward, attention)
    return pipe


if __name__ == "__main__":
    os.environ["IMAGEIO_FFMPEG_EXE"] = "/opt/tianyi/ffmpeg44/bin/ffmpeg"
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=infer.write_rounded_video,
    )
