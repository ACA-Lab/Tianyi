"""Generate video with I2VGen-XL on MetaX C500."""

from pathlib import Path
from types import MethodType

from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.i2vgen_xl import infer
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = infer.load_pipeline(config, pipeline_class=infer.I2VGenXLPipeline)
    # Use eager attention to preserve the causal mask on the C500 text encoder.
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(CLIPAttention.forward, attention)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        image_conditioned=True,
        prepare_condition=infer.prepare_condition,
    )
