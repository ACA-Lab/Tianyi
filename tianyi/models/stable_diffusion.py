"""Load a Diffusers Stable Diffusion checkpoint from the files used for inference."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import download_component


def load_pipeline(config, device="cuda:0", *, upcast_vae=False, **components):
    repo = config["checkpoint"]
    index = hf_hub_download(**repo, filename="model_index.json")
    for filename in config["component_files"]:
        hf_hub_download(**repo, filename=filename)
    snapshot = Path(index).parent
    dtype = getattr(torch, config.get("torch_dtype", "float16"))
    if upcast_vae:
        components["vae"] = Float32Decoder.from_pretrained(
            snapshot, subfolder="vae", torch_dtype=dtype, local_files_only=True
        )
    pipe = StableDiffusionPipeline.from_pretrained(
        snapshot,
        local_files_only=True,
        torch_dtype=dtype,
        **config["load_options"],
        **components,
    ).to(device)
    if upcast_vae:
        pipe.vae.float()
        pipe.vae.register_to_config(force_upcast=False)
    return pipe


def load_single_file(
    config,
    device="cuda:0",
    *,
    scheduler_class=None,
    upcast_vae=False,
    clip_directory=None,
    pipeline_config=None,
    checkpoint_loader=None,
    **components,
):
    checkpoint = hf_hub_download(**config["checkpoint"])
    original_config = hf_hub_download(**config["original_config"])
    if upcast_vae:
        components["vae"] = Float32Decoder.from_single_file(
            checkpoint,
            original_config=original_config,
            subfolder="vae",
            torch_dtype=torch.float16,
            local_files_only=True,
        )
    if clip_directory is None:
        clip_in_root = config.get("clip_in_root", False)
        encoder = download_component(
            config["clip"],
            None if clip_in_root else "text_encoder",
            ["config.json", "model.safetensors"],
        )
        tokens = download_component(
            config.get("clip_tokenizer", config["clip"]),
            None if clip_in_root else "tokenizer",
            [
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "tokenizer_config.json",
            ],
        )
    else:
        encoder = tokens = clip_directory
    text_encoder = CLIPTextModel.from_pretrained(
        encoder, torch_dtype=torch.float16, local_files_only=True
    )
    tokenizer = CLIPTokenizer.from_pretrained(tokens, local_files_only=True)
    if checkpoint_loader is None:
        checkpoint_loader = StableDiffusionPipeline.from_single_file
    pipe = checkpoint_loader(
        checkpoint,
        original_config_file=original_config,
        config=pipeline_config,
        # Use the pinned YAML even if other pipeline configs are cached elsewhere on this machine.
        cache_dir=Path(original_config).parent,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        torch_dtype=torch.float16,
        local_files_only=True,
        safety_checker=None,
        feature_extractor=None,
        **components,
    ).to(device)
    if upcast_vae:
        pipe.vae.float()
        pipe.vae.register_to_config(force_upcast=False)
    if scheduler_class is not None:
        pipe.scheduler = scheduler_class.from_config(config["scheduler"])
    return pipe


def load_embedded_single_file(
    config, *, scheduler_class, upcast_vae=True, device="cuda:0", **components
):
    """Load the checkpoint's own CLIP, UNet and VAE using an external Diffusers config."""
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = download_files(**config["pipeline_config"])
    scheduler = scheduler_class.from_config(config["scheduler"])
    return _load_embedded_pipeline(
        checkpoint, base, scheduler, upcast_vae=upcast_vae, device=device, **components
    )


def sd15_config_directory():
    return snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        revision="451f4fe16113bff5a5d2269ed5ad43b0592e9a14",
        allow_patterns=[
            "model_index.json",
            "*/config.json",
            "scheduler/*.json",
            "tokenizer/*",
            "feature_extractor/*.json",
        ],
    )


def load_sd15_single_file(
    config,
    *,
    scheduler_class=PNDMScheduler,
    upcast_vae=True,
    device="cuda:0",
    **components,
):
    """Use the original SD 1.5 Diffusers configuration with a merged checkpoint."""
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = sd15_config_directory()
    scheduler = scheduler_class.from_pretrained(
        base, subfolder="scheduler", **config.get("scheduler", {})
    )
    return _load_embedded_pipeline(
        checkpoint, base, scheduler, upcast_vae=upcast_vae, device=device, **components
    )


def _load_embedded_pipeline(
    checkpoint, base, scheduler, *, upcast_vae=True, device="cuda:0", **components
):
    processor = CLIPImageProcessor.from_pretrained(
        base, subfolder="feature_extractor", local_files_only=True
    )
    components["feature_extractor"] = processor
    config = str(base)
    if upcast_vae:
        components["vae"] = Float32Decoder.from_single_file(
            checkpoint,
            config=config,
            subfolder="vae",
            torch_dtype=torch.float16,
            local_files_only=True,
        )
    pipe = StableDiffusionPipeline.from_single_file(
        checkpoint,
        config=config,
        scheduler=scheduler,
        safety_checker=None,
        torch_dtype=torch.float16,
        local_files_only=True,
        **components,
    ).to(device)
    if upcast_vae:
        pipe.vae.float()
        pipe.vae.register_to_config(force_upcast=False)
    return pipe


class CPUTextPipeline(StableDiffusionPipeline):
    @property
    def _execution_device(self):
        return self.unet.device

    def encode_prompt(self, prompt, device, *args, **kwargs):
        embeddings = super().encode_prompt(prompt, "cpu", *args, **kwargs)
        return tuple(
            tensor.to(device) if tensor is not None else None for tensor in embeddings
        )


def use_cpu_text(pipe):
    """Run the original text encoder on the CPU at its loaded precision."""
    pipe = CPUTextPipeline(**pipe.components)
    pipe.text_encoder.to("cpu")
    return pipe
