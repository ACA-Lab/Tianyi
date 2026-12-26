"""Generate microscopic images on MetaX C500 with the FP16 CLIP encoder."""

from functools import partial
from pathlib import Path

from torch.nn import LayerNorm

from tianyi.models.microscopic_diffusion import infer
from tianyi.models.text_to_image import generate_image
from tianyi.platforms.MUXI_C500.photomaker_v2 import (
    attention,
    normalization,
    projections,
)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    text = pipe.text_encoder.text_model
    projections.clip(text.encoder, projections.rounded(256), projections.rounded(448))
    quick_gelu = attention.activation("quick")
    for layer in text.encoder.layers:
        attn = layer.self_attn
        attn.forward = partial(attention.encoder_attention, attn, False)
        layer.mlp.activation_fn.forward = quick_gelu
    for norm in text.modules():
        if isinstance(norm, LayerNorm):
            norm.forward = partial(
                normalization.apply, w=norm.weight, b=norm.bias, e=norm.eps
            )
    return pipe


def generate(pipe, prompt, **sampling):
    return generate_image(pipe, f"Microscopic {prompt}", **sampling)


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
