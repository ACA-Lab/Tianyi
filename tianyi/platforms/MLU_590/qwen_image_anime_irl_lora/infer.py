"""Generate images with Qwen-Image Anime IRL LoRA on MLU590."""

from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import QwenImagePipeline
from huggingface_hub import hf_hub_download
from peft.tuners.lora import model as peft_lora
from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors.torch import load_file

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/qwen_image_anime_irl_lora/config.json"
)
ADAPTER = "anime_irl"


def load_pipeline(config):
    pipe = QwenImagePipeline.from_pretrained(
        download_files(**config["base"]),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    peft_lora.is_bnb_available = lambda: False
    peft_lora.is_bnb_4bit_available = lambda: False
    weights = load_file(hf_hub_download(**config["adapter"]), device="cpu")
    state = {
        name.replace(".lora.down.weight", ".lora_A.weight").replace(
            ".lora.up.weight", ".lora_B.weight"
        ): weight
        for name, weight in weights.items()
    }
    pipe.load_lora_weights(state, adapter_name=ADAPTER)
    pipe.set_adapters([ADAPTER], adapter_weights=[1.0])
    count = sum(
        ".lora_A." in name or ".lora_B." in name
        for name, _ in pipe.transformer.named_parameters()
    )
    if count != len(weights):
        raise RuntimeError(f"Loaded {count} LoRA tensors from {len(weights)} weights")

    pipe.transformer.bfloat16()
    pipe.text_encoder.bfloat16()
    pipe.vae.float()
    decode = pipe.vae.decode

    def decode_float32(latents, *args, **kwargs):
        return decode(latents.float(), *args, **kwargs)

    pipe.vae.decode = decode_float32
    for module in pipe.transformer.modules():
        if isinstance(module, BaseTunerLayer):
            module.to(module.get_base_layer().weight.dtype)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        sampling_overrides={"guidance_scale": 0.0},
    )
