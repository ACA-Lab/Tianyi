"""Generate images with Princeton's i1-3B checkpoint at 1024 pixels."""

from pathlib import Path
from types import SimpleNamespace

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download, snapshot_download
from i1_generate import build_model, decode_vae, denoise_latents, encode_prompt
from PIL import Image
from transformers import AutoTokenizer, T5GemmaModel

from tianyi.models.text_to_image import run_cli

DEVICE = torch.device("cuda:0")
DTYPE = torch.bfloat16


def load_pipeline(config):
    checkpoint = hf_hub_download(**config["checkpoint"])
    encoder_path = snapshot_download(**config["text_encoder"])
    vae_path = snapshot_download(**config["vae"])
    model = build_model(DEVICE, checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
    text_encoder = (
        T5GemmaModel.from_pretrained(encoder_path, dtype=DTYPE, local_files_only=True)
        .encoder.to(DEVICE)
        .eval()
    )
    vae = (
        AutoencoderKL.from_pretrained(vae_path, subfolder="vae", local_files_only=True)
        .to(device=DEVICE, dtype=DTYPE)
        .eval()
    )
    return model, tokenizer, text_encoder, vae


@torch.inference_mode()
def generate_image(pipeline, prompt, *, seed, **sampling):
    model, tokenizer, text_encoder, vae = pipeline
    text, mask = encode_prompt(tokenizer, text_encoder, [prompt], DEVICE)
    args = SimpleNamespace(seed=seed, **sampling)
    latents = denoise_latents(model, text, mask, args, DEVICE)
    return Image.fromarray(decode_vae(vae, latents, 1)[0])


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
