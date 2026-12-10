"""Load the author's generator, memory autoencoder, and Wan components."""

import gc
from dataclasses import fields

import torch

from .device import install_kernels


def load_text_encoder(device):
    from utils.wan_wrapper import WanTextEncoder

    class MLUTextEncoder(WanTextEncoder):
        @property
        def device(self):
            return next(self.parameters()).device

    return MLUTextEncoder().eval().to(device=device, dtype=torch.bfloat16)


def load_vae(device):
    from utils.wan_wrapper import WanVAEWrapper

    return WanVAEWrapper().eval().to(device=device, dtype=torch.bfloat16)


def load_generator(weights, sampling, dit, device):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from utils.lora_utils import configure_lora_for_model
    from wan.modules.causal_model_latentmem import CausalWanModel

    install_kernels()
    params = sampling["model_kwargs"]
    core = CausalWanModel(
        **{**dit, "patch_size": tuple(dit["patch_size"])},
        local_attn_size=params["local_attn_size"],
        sink_size=params["sink_size"],
        memory_size=params["memory_size"],
    )
    checkpoint = torch.load(
        weights / "longlive_base.pt", map_location="cpu", weights_only=True, mmap=True
    )
    core.load_state_dict(
        {
            key.replace("_fsdp_wrapped_module.", "")
            .replace("_checkpoint_wrapped_module.", "")
            .replace("_orig_mod.", "")
            .removeprefix("model."): value
            for key, value in checkpoint["generator"].items()
        },
        strict=True,
        assign=True,
    )
    del checkpoint
    gc.collect()

    core.num_frame_per_block = sampling["num_frame_per_block"]
    adapter = sampling["adapter"]
    model = configure_lora_for_model(
        core,
        "generator",
        {key: adapter[key] for key in ("type", "rank", "alpha", "dropout")},
        True,
    )
    checkpoint = torch.load(
        weights / "longlive_lora.pt", map_location="cpu", weights_only=True, mmap=True
    )
    lora = checkpoint["generator_lora"]
    expected = get_peft_model_state_dict(model)
    if set(lora) != set(expected):
        raise ValueError("LongLive LoRA parameters do not match the generator")
    for key in lora:
        if lora[key].shape != expected[key].shape:
            raise ValueError(f"LongLive LoRA shape mismatch for {key}")
    set_peft_model_state_dict(model, lora)
    del checkpoint, lora, expected
    gc.collect()
    return model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)


def load_retrieval_ae(weights, device):
    from ae.config import AEConfig
    from ae.model import LatentAE

    checkpoint = torch.load(
        weights / "ae_latent_mem.pt", map_location="cpu", weights_only=True, mmap=True
    )
    allowed = {field.name for field in fields(AEConfig)}
    config = AEConfig(
        **{key: value for key, value in checkpoint["config"].items() if key in allowed}
    )
    autoencoder = LatentAE(config)
    autoencoder.load_state_dict(checkpoint["model"], strict=True)
    return (
        autoencoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    )
