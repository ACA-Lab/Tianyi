"""Generate images with the native XLabs FLUX.1-dev ControlNet sampler."""

import json
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torch import nn
from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5Tokenizer

from tianyi.models.modelscope_files import download_files


class TextEncoder(nn.Module):
    def __init__(self, tokenizer, encoder, length, output_key):
        super().__init__()
        self.tokenizer = tokenizer
        self.encoder = encoder.eval().requires_grad_(False)
        self.length = length
        self.output_key = output_key

    def forward(self, text):
        tokens = self.tokenizer(
            text,
            truncation=True,
            max_length=self.length,
            padding="max_length",
            return_tensors="pt",
        )
        return self.encoder(
            input_ids=tokens.input_ids.to(self.encoder.device),
            attention_mask=None,
            output_hidden_states=False,
        )[self.output_key]


def load_base(*, device="cuda"):
    torch.set_num_threads(4)
    base = json.loads(Path(__file__).with_name("base.json").read_text())
    text = download_files(**base["text"])
    weights = download_files(**base["flat"])
    # XLabs binds both flat model paths when it imports its model configuration.
    os.environ["FLUX_DEV"] = str(weights / "flux1-dev.safetensors")
    os.environ["AE"] = str(weights / "ae.safetensors")
    from src.flux.xflux_pipeline import XFluxPipeline

    options = {"local_files_only": True, "torch_dtype": torch.bfloat16}
    clip = TextEncoder(
        CLIPTokenizer.from_pretrained(text / "tokenizer", local_files_only=True),
        CLIPTextModel.from_pretrained(text / "text_encoder", **options),
        77,
        "pooler_output",
    ).to(device)
    t5 = TextEncoder(
        T5Tokenizer.from_pretrained(text / "tokenizer_2", local_files_only=True),
        T5EncoderModel.from_pretrained(text / "text_encoder_2", **options),
        512,
        "last_hidden_state",
    ).to(device)
    return XFluxPipeline("flux-dev", device, offload=True, clip=clip, t5=t5)


def load_pipeline(config, *, annotator=None, device="cuda"):
    pipe = load_base(device=device)
    detector = annotator(config) if annotator else None
    pipe.set_controlnet(
        config["condition"],
        local_path=hf_hub_download(**config["controlnet"]),
        annotator=detector,
    )
    return pipe


@torch.inference_mode()
def generate(pipe, request, sampling):
    with Image.open(request["image"]) as reference:
        image = pipe(
            request["prompt"],
            controlnet_image=reference.convert("RGB"),
            seed=request["seed"],
            **sampling,
        )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
