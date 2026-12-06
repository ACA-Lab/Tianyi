"""Generate images with the AWPortraitCN LoRA on MLU590."""

import json
from hashlib import file_digest
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
from diffusers import FluxPipeline
from huggingface_hub import hf_hub_download
from peft.tuners.lora import model as peft_lora
from peft.tuners.tuners_utils import BaseTunerLayer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.t5 import use_weight_dtype_for_norms

MODELS = Path(__file__).resolve().parents[3] / "models"
ADAPTER_NAME = "indexed"
ADAPTER_SHA256 = "924bac0121682a78c4121e00f8b1030141e1e4eeb9ca714fddc056d662b93dbf"
ADAPTER_TENSORS = 988


def cast_transformer_input(value):
    if torch.is_tensor(value) and value.is_floating_point():
        return value.to(torch.float16)
    if isinstance(value, (list, tuple)):
        return type(value)(cast_transformer_input(item) for item in value)
    return value


def cast_transformer_args(_transformer, args, kwargs):
    return cast_transformer_input(args), {
        key: cast_transformer_input(value) for key, value in kwargs.items()
    }


def load_pipeline(config):
    bases = json.loads((MODELS / "lora_bases.json").read_text())
    base = download_files(**bases[config["base"]]["checkpoint"])
    vae = Float32Decoder.from_pretrained(
        base,
        subfolder="vae",
        torch_dtype=torch.float32,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe = FluxPipeline.from_pretrained(
        base,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
        local_files_only=True,
    )
    pipe.text_encoder.half()
    pipe.text_encoder_2.float()
    use_weight_dtype_for_norms(pipe.text_encoder_2)
    pipe.transformer.register_forward_pre_hook(cast_transformer_args, with_kwargs=True)

    peft_lora.is_bnb_available = lambda: False
    peft_lora.is_bnb_4bit_available = lambda: False
    adapter = Path(hf_hub_download(**config["lora"]))
    with adapter.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ADAPTER_SHA256:
            raise ValueError(f"Unexpected AWPortraitCN adapter SHA-256 for {adapter}")
    pipe.load_lora_weights(
        str(adapter.parent),
        weight_name=adapter.name,
        adapter_name=ADAPTER_NAME,
        local_files_only=True,
    )
    pipe.set_adapters([ADAPTER_NAME], adapter_weights=[1.0])
    tensors = sum(".lora_" in name for name, _ in pipe.transformer.named_parameters())
    if tensors != ADAPTER_TENSORS or pipe.get_active_adapters() != [ADAPTER_NAME]:
        raise ValueError(
            f"Expected {ADAPTER_TENSORS} active AWPortraitCN tensors, found {tensors}"
        )
    for module in pipe.transformer.modules():
        if isinstance(module, BaseTunerLayer):
            module.to(module.get_base_layer().weight.dtype)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        MODELS / "shakker_awportrait_cn/config.json",
        __doc__,
        sampling_overrides={
            "generator_device": "cpu",
            "height": 1024,
            "width": 1024,
            "num_inference_steps": 28,
            "max_sequence_length": 512,
        },
    )
