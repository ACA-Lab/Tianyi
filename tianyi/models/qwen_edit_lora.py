"""Load the frozen Qwen Image Edit bases and LoRA weights used for ImgEdit50."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPipeline, QwenImageEditPlusPipeline
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

from tianyi.models.diffusers_img2img import sample_image

EDIT_2509 = {
    "pretrained_model_name_or_path": "Qwen/Qwen-Image-Edit-2509",
    "revision": "d3968ef930e841f4c73640fb8afa3b306a78167e",
}
EDIT = {
    "pretrained_model_name_or_path": "Qwen/Qwen-Image-Edit",
    "revision": "ac7f9318f633fc4b5778c59367c8128225f1e3de",
}
EDIT_2511 = {
    "pretrained_model_name_or_path": "Qwen/Qwen-Image-Edit-2511",
    "revision": "6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9",
}
LIGHTNING = {
    "repo_id": "lightx2v/Qwen-Image-Lightning",
    "revision": "e74da8d4e71a54b341de86aa9f8d2509165aa513",
    "filename": "Qwen-Image-Lightning-8steps-V1.1.safetensors",
}


def _load_base(pipe_cls, base, cpu_threads=4):
    if cpu_threads is not None:
        torch.set_num_threads(cpu_threads)
    return pipe_cls.from_pretrained(**base, torch_dtype=torch.bfloat16)


def _load_adapter(pipe, snapshot, name=None):
    path = Path(hf_hub_download(**snapshot))
    pipe.load_lora_weights(str(path.parent), weight_name=path.name, adapter_name=name)


def load_lightning(config, *, offload_device=None):
    pipe = _load_base(QwenImageEditPlusPipeline, EDIT_2509)
    name = config["adapter_name"]
    _load_adapter(pipe, config["lora"], name)
    _load_adapter(pipe, LIGHTNING, "lightning_v11")
    pipe.set_adapters([name, "lightning_v11"], adapter_weights=[1.0, 1.0])
    kwargs = {} if offload_device is None else {"device": offload_device}
    pipe.enable_sequential_cpu_offload(**kwargs)
    return pipe


def edit_contained(pipe, request, sampling, *, size=None):
    with Image.open(request["image"]) as source:
        image = ImageOps.contain(
            source.convert("RGB"),
            size or (sampling["width"], sampling["height"]),
            Image.Resampling.LANCZOS,
        )
    sample_image(pipe, request, sampling, image, generator_device="cpu")


def load_light_restoration(config, *, offload_device=None):
    pipe = _load_base(QwenImageEditPlusPipeline, EDIT_2509)
    kwargs = {} if offload_device is None else {"device": offload_device}
    pipe.enable_sequential_cpu_offload(**kwargs)
    name = config["adapter_name"]
    _load_adapter(pipe, config["lora"], name)
    pipe.set_adapters([name], adapter_weights=[1.0])
    return pipe


def load_single(
    config,
    *,
    base=EDIT_2509,
    pipeline_class=QwenImageEditPlusPipeline,
    cpu_threads=4,
    load_adapter=_load_adapter,
    offload_device=None,
    device=None,
):
    pipe = _load_base(pipeline_class, base, cpu_threads)
    name = config.get("adapter_name")
    load_adapter(pipe, config["lora"], name)
    if "adapter_weight" in config:
        pipe.set_adapters([name], adapter_weights=[config["adapter_weight"]])
    if device is not None:
        return pipe.to(device)
    kwargs = {} if offload_device is None else {"device": offload_device}
    pipe.enable_sequential_cpu_offload(**kwargs)
    return pipe


def load_original(config, *, offload_device=None, device=None):
    return load_single(
        config,
        base=EDIT,
        pipeline_class=QwenImageEditPipeline,
        offload_device=offload_device,
        device=device,
    )


def edit_rgb(pipe, request, sampling, *, prompt_prefix="", size=None, image_list=False):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    if size is not None:
        image = image.resize(size)
    if prompt_prefix:
        request = {**request, "prompt": prompt_prefix + request["prompt"]}
    sample_image(
        pipe,
        request,
        sampling,
        [image] if image_list else image,
        generator_device="cpu",
    )


def edit_rgb_pair(pipe, request, sampling, *, size=None, generator_device="cpu"):
    source_path, reference_path = request["image"]
    with Image.open(source_path) as source, Image.open(reference_path) as reference:
        images = [source.convert("RGB"), reference.convert("RGB")]
    if size is not None:
        images = [image.resize(size) for image in images]
    sample_image(pipe, request, sampling, images, generator_device=generator_device)
