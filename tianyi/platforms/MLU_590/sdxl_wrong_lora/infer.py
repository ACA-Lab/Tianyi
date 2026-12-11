"""Generate images with SDXL Wrong LoRA on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/sdxl_wrong_lora/config.json"
LATENT_SHAPE = (1, 4, 128, 128)
WORD_MASK = 0xFFFFFFFF


def multiply_words(word, factor):
    low, high = word & 0xFFFF, (word >> 16) & 0xFFFF
    factor_low, factor_high = factor & 0xFFFF, factor >> 16
    bottom = low * factor_low
    carry = high * factor_low + ((bottom >> 16) & 0xFFFF)
    middle = low * factor_high + (carry & 0xFFFF)
    upper = high * factor_high + ((carry >> 16) & 0xFFFF) + ((middle >> 16) & 0xFFFF)
    return upper, ((middle & 0xFFFF) << 16) | (bottom & 0xFFFF)


def unsigned_float(word):
    return ((word >> 16) & 0xFFFF).float() * 65536.0 + (word & 0xFFFF).float()


def signed_word(word):
    return (word + (1 << 31)) % (1 << 32) - (1 << 31)


def initial_latents(seed, device):
    # The archived 1024px draw uses lane 0 of one Philox subsequence per element.
    subsequence = torch.arange(65536, dtype=torch.int32, device=device)
    zero = torch.zeros_like(subsequence)
    x, y, z, w = zero, zero, subsequence, zero
    key0, key1 = seed & WORD_MASK, (seed >> 32) & WORD_MASK
    for _ in range(10):
        high_x, low_x = multiply_words(x, 0xD2511F53)
        high_z, low_z = multiply_words(z, 0xCD9E8D57)
        x, y = high_z ^ y ^ signed_word(key0), low_z
        z, w = high_x ^ w ^ signed_word(key1), low_x
        key0 = (key0 + 0x9E3779B9) & WORD_MASK
        key1 = (key1 + 0xBB67AE85) & WORD_MASK

    # Keep the archived FP32 Box–Muller operations before casting to FP16.
    unit = 2**-32
    turn = 1.462918119976564e-9
    uniform = unsigned_float(x) * unit + unit / 2
    angle = unsigned_float(y) * turn + turn / 2
    value = torch.sin(angle) * torch.sqrt(torch.log(uniform) * -2.0)
    return (value * 1.0 + 0.0).to(torch.float16).reshape(LATENT_SHAPE)


def load_pipeline(config):
    from diffusers import AutoencoderKL
    from huggingface_hub import snapshot_download
    from peft.tuners.lora import model as peft_lora

    from tianyi.models.sdxl_lora import load_pipeline as load_sdxl_lora

    peft_lora.is_bnb_available = lambda: False
    peft_lora.is_bnb_4bit_available = lambda: False
    vae = AutoencoderKL.from_pretrained(
        snapshot_download(**config["vae"]),
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=True,
    )
    pipe = load_sdxl_lora(config, "mlu:0", vae=vae, add_watermarker=False)
    torch.set_num_threads(8)
    return pipe


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    generator = torch.Generator(generator_device).manual_seed(seed)
    latents = initial_latents(generator.initial_seed(), generator.device)
    generator.set_offset(4)
    return pipe(prompt=prompt, generator=generator, latents=latents, **sampling).images[
        0
    ]


def main():
    for name in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None
    set_precision()
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=generate,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
