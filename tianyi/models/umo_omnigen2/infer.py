"""Edit an RGB image with the UMO OmniGen2 adapter and the author's scheduler."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
from omnigen2.models.transformers.transformer_omnigen2 import OmniGen2Transformer2DModel
from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
from omnigen2.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from peft import LoraConfig
from PIL import Image
from safetensors.torch import load_file
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device=None):
    base = download_files(**config["base"])
    weights = {"pretrained_model_name_or_path": base, "torch_dtype": torch.bfloat16}
    transformer = OmniGen2Transformer2DModel.from_pretrained(
        **weights, subfolder="transformer"
    )
    transformer.add_adapter(
        LoraConfig(
            r=512,
            lora_alpha=512,
            lora_dropout=0,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
    )
    adapter = load_file(
        hf_hub_download(**config["adapter"]),
        device="cpu" if device is not None else "cuda:0",
    )
    keys = transformer.load_state_dict(adapter, strict=False)
    if keys.unexpected_keys or any("lora_" in key for key in keys.missing_keys):
        raise ValueError("UMO adapter keys do not match the OmniGen2 transformer")
    del adapter
    transformer.fuse_lora(lora_scale=1, safe_fusing=False, adapter_names=["default"])
    transformer.unload_lora()
    pipe = OmniGen2Pipeline(
        transformer=transformer,
        vae=AutoencoderKL.from_pretrained(**weights, subfolder="vae"),
        scheduler=FlowMatchEulerDiscreteScheduler(),
        mllm=Qwen2_5_VLForConditionalGeneration.from_pretrained(
            **weights, subfolder="mllm"
        ),
        processor=Qwen2_5_VLProcessor.from_pretrained(base / "processor"),
    )
    if device is None:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    result = pipe(
        prompt=request["prompt"],
        input_images=[image],
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
