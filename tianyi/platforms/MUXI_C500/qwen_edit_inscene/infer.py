"""Edit images with the FlyMyAI InScene LoRA on one MetaX C500."""

from functools import partial
from pathlib import Path
from types import MethodType

import peft.tuners.lora.model as lora
import torch
from accelerate import hooks

from tianyi.models import qwen_edit_lora as qwen
from tianyi.models.qwen_edit_inscene import infer
from tianyi.platforms.MUXI_C500.qwen_2509_material_transfer.infer import (
    enable_antialias,
)
from tianyi.platforms.MUXI_C500.qwen_edit_inscene.vae import normalize


def load_pipeline(config):
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    hooks.set_module_tensor_to_device = partial(
        hooks.set_module_tensor_to_device, clear_cache=False
    )
    pipe = qwen._load_base(qwen.QwenImageEditPipeline, qwen.EDIT)
    qwen._load_adapter(pipe, config["lora"], None)
    enable_antialias(pipe.processor.image_processor)
    for layer in pipe.vae.modules():
        if type(layer).__name__ == "QwenImageRMS_norm":
            layer.forward = MethodType(normalize, layer)
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    infer.run_cli(
        load_pipeline,
        torch.inference_mode()(infer.edit),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
