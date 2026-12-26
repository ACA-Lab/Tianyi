"""Transfer a photographed pose onto a portrait with the two AnyPose LoRAs and Lightning."""

from functools import partial
from pathlib import Path

import torch
from accelerate import dispatch_model, infer_auto_device_map
from diffusers import QwenImageEditPlusPipeline, QwenImageTransformer2DModel
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from tianyi.models.image_to_image import run_cli
from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb_pair


def pose_state(path):
    state = load_file(path, device="cpu")
    return {
        name.replace("diffusion_model.", "transformer.", 1)
        .replace(".lora_down.weight", ".lora_A.weight")
        .replace(".lora_up.weight", ".lora_B.weight")
        .replace(".lora.down.weight", ".lora_A.weight")
        .replace(".lora.up.weight", ".lora_B.weight"): value
        for name, value in state.items()
    }


def create_pipeline(config, pipeline_class):
    torch.set_num_threads(4)
    transformer = QwenImageTransformer2DModel.from_pretrained(
        **EDIT_2511,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    pipe = pipeline_class.from_pretrained(
        **EDIT_2511, transformer=transformer, torch_dtype=torch.bfloat16
    )
    source = config["pose_adapters"]
    for name, filename in source["files"].items():
        path = hf_hub_download(source["repo_id"], filename, revision=source["revision"])
        pipe.load_lora_weights(
            pose_state(path), adapter_name=name, low_cpu_mem_usage=False
        )
    lightning = load_file(hf_hub_download(**config["lightning"]), device="cpu")
    pipe.load_lora_weights(
        pipe.lora_state_dict(lightning),
        adapter_name="lightning",
        low_cpu_mem_usage=False,
    )
    pipe.set_adapters(
        [*source["files"], "lightning"], adapter_weights=config["adapter_weights"]
    )
    return pipe


def load_pipeline(config):
    pipe = create_pipeline(config, QwenImageEditPlusPipeline)
    transformer = pipe.transformer
    devices = infer_auto_device_map(
        transformer,
        max_memory={0: "18GiB", 1: "24GiB"},
        dtype=torch.bfloat16,
        no_split_module_classes=transformer._no_split_modules,
    )
    pipe.transformer = dispatch_model(transformer, device_map=devices, main_device=0)
    pipe.text_encoder.to("cuda:0")
    pipe.vae.to("cuda:0")
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit_rgb_pair, generator_device="cuda:0"),
        Path(__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
