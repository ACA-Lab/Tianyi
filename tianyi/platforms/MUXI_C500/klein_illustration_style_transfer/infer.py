"""Transfer illustration style with FLUX.2 Klein 4B on MetaX C500."""

from functools import partial

from diffusers.loaders.lora_pipeline import (
    _convert_non_diffusers_flux2_lora_to_diffusers,
)
from peft.tuners.lora import model as peft_lora
from safetensors.torch import load_file

from tianyi.models.klein_illustration_style_transfer import infer

KOHYA_MODULES = {
    "img_attn_proj": "img_attn.proj",
    "img_attn_qkv": "img_attn.qkv",
    "txt_attn_proj": "txt_attn.proj",
    "txt_attn_qkv": "txt_attn.qkv",
    "img_mlp_0": "img_mlp.0",
    "img_mlp_2": "img_mlp.2",
    "txt_mlp_0": "txt_mlp.0",
    "txt_mlp_2": "txt_mlp.2",
    "linear1": "linear1",
    "linear2": "linear2",
}


def load_kohya_adapter(pipe, adapter):
    state = load_file(str(adapter))
    # This adapter uses the same alpha for each module.
    alpha = next(value.item() for key, value in state.items() if key.endswith(".alpha"))
    weights = {}
    for key, value in state.items():
        if key.endswith(".alpha"):
            continue
        block, _, index, target = key.removeprefix("lora_unet_").split("_", 3)
        module, part = target.split(".", 1)
        weights[
            f"diffusion_model.{block}_blocks.{index}.{KOHYA_MODULES[module]}.{part}"
        ] = value
    converted = _convert_non_diffusers_flux2_lora_to_diffusers(weights)
    network_alphas = {
        f"{key.removesuffix('.weight')}.alpha": alpha
        for key in converted
        if key.endswith(".lora_A.weight")
    }
    peft_lora.is_bnb_available = lambda: False
    peft_lora.is_bnb_4bit_available = lambda: False
    pipe.transformer.load_lora_adapter(
        converted,
        prefix="transformer",
        network_alphas=network_alphas,
        adapter_name="default",
    )


load_pipeline = partial(infer.load_pipeline, load_adapter=load_kohya_adapter)

if __name__ == "__main__":
    infer.run_cli(load_pipeline, infer.edit, infer.CONFIG, __doc__, image_count=2)
