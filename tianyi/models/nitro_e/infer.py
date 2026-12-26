"""Generate images with AMD's distilled 512-pixel Nitro-E checkpoint."""

from pathlib import Path

import torch
from core.models.emmdit_pipeline import EMMDiTPipeline
from core.models.transformer_emmdit import EMMDiTTransformer
from diffusers import AutoencoderDC, FlowMatchEulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0", *, vae_device_map=None):
    checkpoint = hf_hub_download(**config["checkpoint"])
    encoder_path = download_files(**config["text_encoder"])
    vae_path = download_files(**config["vae"])
    device = torch.device(device)
    dtype = torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(encoder_path, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    encoder = AutoModelForCausalLM.from_pretrained(
        encoder_path, torch_dtype=dtype, local_files_only=True
    ).to(device)
    vae = AutoencoderDC.from_pretrained(
        vae_path,
        torch_dtype=dtype,
        local_files_only=True,
        device_map=vae_device_map,
    )
    if vae_device_map is None:
        vae.to(device)
    vae.eval()

    transformer = EMMDiTTransformer(sample_size=16, use_sub_attn=True).eval()
    transformer.load_state_dict(load_file(checkpoint, device="cpu"))
    transformer.to(device=device, dtype=dtype)
    scheduler = FlowMatchEulerDiscreteScheduler(1000)
    return EMMDiTPipeline(tokenizer, encoder, vae, transformer, scheduler)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
