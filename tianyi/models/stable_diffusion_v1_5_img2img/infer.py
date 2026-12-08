"""Edit images with the original SD 1.5 EMA-only checkpoint and CLIP encoder."""

from pathlib import Path

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config):
    checkpoint = download_files(**config["checkpoint"])
    clip = download_files(**config["clip"])
    base = snapshot_download(
        **config["pipeline_config"],
        allow_patterns=[
            "model_index.json",
            "*/config.json",
            "scheduler/scheduler_config.json",
        ],
    )
    encoder = CLIPTextModel.from_pretrained(
        clip / "text_encoder", torch_dtype=torch.float16, local_files_only=True
    )
    tokenizer_path = snapshot_download(**config["tokenizer"])
    tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    return StableDiffusionImg2ImgPipeline.from_single_file(
        str(checkpoint / "v1-5-pruned-emaonly.safetensors"),
        config=base,
        original_config_file=str(checkpoint / "v1-inference.yaml"),
        text_encoder=encoder,
        tokenizer=tokenizer,
        torch_dtype=torch.float16,
        safety_checker=None,
        feature_extractor=None,
        local_files_only=True,
    ).to("cuda:0")


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as original:
        image = original.convert("RGB").resize((512, 512))
    generator = torch.Generator("cuda:0").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"], image=image, generator=generator, **sampling
    ).images[0]
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
