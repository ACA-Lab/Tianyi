"""Run the BF16 FLUX.1 Kontext base with single-card MLU offload."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config, *, attach=None, prepare=None, load_lora_first=False):
    import peft.tuners.lora.model as lora_model

    from tianyi.models.kontext_dev.model import apply_lora, load_base

    torch.set_num_threads(4)
    set_precision()
    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    pipe = load_base()
    position_embedding = pipe.transformer.pos_embed
    forward = position_embedding.forward

    def position_on_cpu(ids):
        if ids.device.type != "mlu":
            return forward(ids)
        cosine, sine = forward(ids.float().cpu())
        return cosine.to(ids.device), sine.to(ids.device)

    position_embedding.forward = position_on_cpu
    if prepare is not None:
        prepare(pipe)
    attach = attach or apply_lora
    if load_lora_first:
        attach(pipe, config["lora"])
    pipe.enable_model_cpu_offload(device="mlu:0")
    if not load_lora_first:
        attach(pipe, config["lora"])
    return pipe, config.get("prompt_prefix", "")


def load_native_base():
    for name in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[name] = None

    import peft.tuners.lora.model as lora

    from tianyi.models.kontext_dev.model import load_base

    torch.set_num_threads(4)
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    return load_base()


def load_then_offload(config):
    from tianyi.models.kontext_dev.model import apply_lora

    pipe = load_native_base()
    apply_lora(pipe, config["lora"])
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    return pipe, config["prompt_prefix"]
