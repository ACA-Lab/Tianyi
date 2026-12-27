"""Load Nunchaku's Qwen edit transformer with its BF16 encoders and VAE."""

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from nunchaku.models.transformers.transformer_qwenimage import (
    NunchakuQwenImageTransformer2DModel,
)
from PIL import Image

from tianyi.models.diffusers_img2img import sample_image


class QwenTransformerWithTextLengths(NunchakuQwenImageTransformer2DModel):
    """Supply the token count expected by Nunchaku 1.0.1 when Diffusers 0.37 omits it."""

    def forward(
        self, hidden_states, encoder_hidden_states, *, txt_seq_lens=None, **kwargs
    ):
        if txt_seq_lens is None:
            txt_seq_lens = [encoder_hidden_states.shape[1]]
        return super().forward(
            hidden_states, encoder_hidden_states, txt_seq_lens=txt_seq_lens, **kwargs
        )


def load_pipeline(
    config,
    *,
    pipeline_class,
    transformer_class=NunchakuQwenImageTransformer2DModel,
    prepare_transformer=None,
    offload_device=None,
):
    if "cpu_threads" in config:
        torch.set_num_threads(config["cpu_threads"])
    weight = hf_hub_download(**config["transformer"])
    transformer = transformer_class.from_pretrained(weight)
    if prepare_transformer is not None:
        prepare_transformer(transformer)
    base = snapshot_download(
        **config["base"],
        allow_patterns=[
            "model_index.json",
            "processor/*",
            "scheduler/*",
            "text_encoder/*",
            "tokenizer/*",
            "vae/*",
        ],
    )
    pipe = pipeline_class.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.enable_model_cpu_offload(device=offload_device)
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device="cpu")
