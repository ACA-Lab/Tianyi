"""Generate an image from a caption and a reference face mesh."""

import json
from pathlib import Path

import torch
from controlnet_aux.mediapipe_face import MediapipeFaceDetector
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    UniPCMultistepScheduler,
)
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.controlnet_mediapipe_face.face_mesh import render_face
from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda:0"):
    controlnet = ControlNetModel.from_pretrained(
        **config["controlnet"], variant="fp16", torch_dtype=torch.float16
    )
    models = Path(__file__).parents[1]
    clip_source = json.loads((models / "lora_bases.json").read_text())["flux_1_dev"][
        "checkpoint"
    ]
    clip_files = {
        name: digest
        for name, digest in clip_source["files"].items()
        if name.startswith(("text_encoder/", "tokenizer/"))
    }
    clip = download_files(clip_source["repo_id"], clip_source["revision"], clip_files)
    checkpoint = hf_hub_download(
        **config["base"], filename="v1-5-pruned-emaonly.safetensors"
    )
    original = hf_hub_download(**config["base"], filename="v1-inference.yaml")
    pipe = StableDiffusionControlNetPipeline.from_single_file(
        checkpoint,
        controlnet=controlnet,
        original_config_file=original,
        text_encoder=CLIPTextModel.from_pretrained(
            clip / "text_encoder", torch_dtype=torch.float16
        ),
        tokenizer=CLIPTokenizer.from_pretrained(clip / "tokenizer"),
        safety_checker=None,
        feature_extractor=None,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe, MediapipeFaceDetector()


def generate(runtime, request, sampling, *, sample=None):
    pipe, detector = runtime
    with Image.open(request["image"]) as source:
        condition = render_face(detector, source.convert("RGB"))
    if sample is not None:
        return sample(pipe, request, sampling, condition)
    generator = torch.Generator(device="cuda:0").manual_seed(request["seed"])
    with torch.inference_mode():
        image = pipe(
            prompt=request["prompt"], image=condition, generator=generator, **sampling
        ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
