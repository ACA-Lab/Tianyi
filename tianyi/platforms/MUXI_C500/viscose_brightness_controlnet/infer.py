"""Generate a Stable Diffusion image on MetaX C500 from a luminance map."""

import json
from pathlib import Path

import torch
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
)
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, device="cuda:0"):
    shared_base = (
        Path(__file__).resolve().parents[3] / "models/sd15_controlnet/base.json"
    )
    sources = json.loads(shared_base.read_text())
    base = download_files(**sources["base"])
    base_config = sources["config"]
    base_config["allow_patterns"].append("feature_extractor/preprocessor_config.json")
    metadata = snapshot_download(**base_config)

    source = config["controlnet"]
    checkpoint = hf_hub_download(**source)
    control_config = hf_hub_download(
        source["repo_id"], filename="config.json", revision=source["revision"]
    )
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    controlnet = ControlNetModel.from_single_file(
        checkpoint, config=str(Path(control_config).parent), **options
    )

    clip = snapshot_download(
        **config["clip"],
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ],
    )
    pipe = StableDiffusionControlNetPipeline.from_single_file(
        str(base / "v1-5-pruned-emaonly.safetensors"),
        original_config=str(base / "v1-inference.yaml"),
        config=metadata,
        controlnet=controlnet,
        text_encoder=CLIPTextModel.from_pretrained(
            clip, use_safetensors=True, **options
        ),
        tokenizer=CLIPTokenizer.from_pretrained(clip, local_files_only=True),
        safety_checker=None,
        **options,
    ).to(device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    return pipe


def generate(pipe, request, sampling, *, generator_device="cpu"):
    with Image.open(request["image"]) as condition:
        sample_image(
            pipe,
            request,
            sampling,
            condition.convert("L"),
            generator_device=generator_device,
        )


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = True
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
