"""Run the BF16 Z-Image pipeline from a plain E4M3 FP8 checkpoint."""

from fcntl import LOCK_EX, flock
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import ZImagePipeline, ZImageTransformer2DModel
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
from torch.hub import get_dir

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.fp8 import lookup, widening_table
from tianyi.platforms.MLU_590.z_image_rope import install

BASE = {
    "repo_id": "Tongyi-MAI/Z-Image-Turbo",
    "revision": "f332072aa78be7aecdf3ee76d5c247082da564a6",
    "allow_patterns": [
        "model_index.json",
        "scheduler/*",
        "text_encoder/*",
        "tokenizer/*",
        "transformer/config.json",
        "vae/*",
    ],
}


def verify(path, expected):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Unexpected checkpoint SHA-256 for {path}: {digest}")


def convert_weights(source, destination):
    table = widening_table(torch.device("cpu"), torch.bfloat16)
    state = {}
    with safe_open(source, framework="pt", device="cpu") as weights:
        for name in sorted(weights.keys()):
            tensor = weights.get_tensor(name)
            if tensor.dtype != torch.float8_e4m3fn:
                raise ValueError(f"Expected E4M3 weight for {name}")
            widened = lookup(tensor.view(torch.uint8), table)
            if not torch.isfinite(widened).all().item():
                raise ValueError(f"Nonfinite FP8 weight for {name}")
            state[name] = widened
    save_file(state, destination)


def prepare_weights(config):
    root = Path(get_dir()) / "z-image-fp8" / config["bf16_sha256"]
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "transformer.safetensors"
    with (root / "conversion.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if destination.is_file():
            return destination
        source = Path(hf_hub_download(**config["fp8"]))
        verify(source, config["fp8_sha256"])
        with TemporaryDirectory(dir=root) as scratch:
            converted = Path(scratch) / destination.name
            convert_weights(source, converted)
            verify(converted, config["bf16_sha256"])
            converted.replace(destination)
    return destination


def load_pipeline(config):
    transformer_weights = prepare_weights(config)
    base = Path(snapshot_download(**BASE))
    transformer = ZImageTransformer2DModel.from_single_file(
        str(transformer_weights),
        config=str(base / "transformer"),
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    return ZImagePipeline.from_pretrained(
        base,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    ).to("mlu:0")


@torch.inference_mode()
def generate(pipe, prompt, *, seed, generator_device, **sampling):
    embeds, negative = pipe.encode_prompt(
        prompt=prompt,
        device=pipe._execution_device,
        do_classifier_free_guidance=True,
        negative_prompt="",
    )
    return pipe(
        prompt_embeds=embeds,
        negative_prompt_embeds=[torch.zeros_like(value) for value in negative],
        generator=torch.Generator(device=generator_device).manual_seed(seed),
        **sampling,
    ).images[0]


def run(config, description):
    install(angles_on_device=True)
    run_cli(load_pipeline, config, description, generate=generate)
