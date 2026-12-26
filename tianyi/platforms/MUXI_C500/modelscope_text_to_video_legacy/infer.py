"""Generate ModelScope 1.7B Legacy clips with the CLIP causal mask applied on MetaX C500."""

from pathlib import Path
from types import MethodType

from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.modelscope_text_to_video_legacy import infer
from tianyi.models.video_diffusion import run_cli, write_truncated_video


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # C500 SDPA lets later tokens change the first CLIP token.
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(CLIPAttention.forward, attention)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=write_truncated_video,
    )
