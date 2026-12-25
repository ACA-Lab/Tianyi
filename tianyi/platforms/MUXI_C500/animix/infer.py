"""Generate anime illustrations with AniMix on MetaX C500."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler
from diffusers.models.attention_processor import AttnProcessor
from huggingface_hub import hf_hub_download
from transformers.models.clip.modeling_clip import CLIPAttention

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.x_mix_v2.pipeline import (
    conditioning,
    load_legacy_weights,
    load_pipeline,
)


def load_model(config):
    pipe = load_pipeline(config, scheduler_class=DPMSolverMultistepScheduler)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]
    )
    embeddings = config["embeddings"]
    easy = hf_hub_download(**embeddings["EasyNegative"])
    pipe.load_textual_inversion(easy, token="EasyNegative")
    hand = embeddings["badhandv4"].copy()
    weights = load_legacy_weights(hand, hand.pop("sha256"))
    (tensor,) = weights["string_to_param"].values()
    pipe.load_textual_inversion(tensor.contiguous(), token="badhandv4")

    pipe.unet.set_attn_processor(AttnProcessor())
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = CLIPAttention.forward.__get__(attention)
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, negative_prompt, clip_skip, **sampling):
    inputs = conditioning(pipe, prompt, negative_prompt, clip_skip, seed)
    return pipe(**inputs, **sampling).images[0]


if __name__ == "__main__":
    run_cli(
        load_model, Path(__file__).with_name("config.json"), __doc__, generate=generate
    )
