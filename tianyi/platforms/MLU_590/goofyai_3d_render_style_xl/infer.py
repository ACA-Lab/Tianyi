"""Run 3D Render Style XL on MLU590."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590 import clip_fp16
from tianyi.platforms.MLU_590.dreammat.layers import convolution
from tianyi.platforms.MLU_590.kohaku_xl_epsilon import tables
from tianyi.platforms.MLU_590.kohaku_xl_epsilon.precision import layer_norm
from tianyi.platforms.MLU_590.sdxl_base_lora import load_pipeline
from tianyi.platforms.MLU_590.trinart_cuda_successor import clip

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/goofyai_3d_render_style_xl/config.json"
)


def encode(pipe, prompt):
    hidden = []
    for tokenizer, encoder in (
        (pipe.tokenizer, pipe.text_encoder),
        (pipe.tokenizer_2, pipe.text_encoder_2),
    ):
        ids = tokenizer(
            prompt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        ).input_ids
        result = encoder(ids, output_hidden_states=True)
        hidden.append(result.hidden_states[-2])
    return torch.cat(hidden, dim=-1), result.text_embeds


def load(config):
    pipe = load_pipeline(config)
    text = SimpleNamespace(
        tokenizer=pipe.tokenizer,
        tokenizer_2=pipe.tokenizer_2,
        text_encoder=pipe.text_encoder.cpu(),
        text_encoder_2=pipe.text_encoder_2.cpu(),
    )
    pipe.register_modules(text_encoder=None, text_encoder_2=None)
    clip.install(text.text_encoder)
    clip_fp16.prepare(text.text_encoder_2)

    roots = tables.load(tables.RSQRT, torch.int32, pipe.unet.device)
    for layer in pipe.unet.modules():
        if isinstance(layer, nn.LayerNorm) and layer.normalized_shape == (640,):
            layer.forward = partial(layer_norm, roots, layer)
        elif type(layer) is nn.Conv2d and layer.bias is not None:
            layer.forward = partial(convolution, layer)
    return pipe, text


@torch.inference_mode()
def generate(models, prompt, *, seed, generator_device, **sampling):
    pipe, text = models
    torch.set_num_threads(4)
    hidden, pooled = encode(text, prompt)
    torch.set_num_threads(8)
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    return pipe(
        prompt_embeds=hidden.to(pipe.unet.device),
        pooled_prompt_embeds=pooled.to(pipe.unet.device),
        generator=generator,
        **sampling,
    ).images[0]


if __name__ == "__main__":
    run_cli(load, CONFIG, __doc__, generate=generate)
