"""Generate an image variation from the source's CLIP image embedding."""

from pathlib import Path

import torch
from diffusers import StableDiffusionImageVariationPipeline
from huggingface_hub import snapshot_download
from PIL import Image
from torchvision import transforms

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).with_name("config.json")
PREPROCESS = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Resize(
            (224, 224),
            interpolation=transforms.InterpolationMode.BICUBIC,
            antialias=False,
        ),
        transforms.Normalize(
            (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        ),
    ]
)


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(4)
    weights = snapshot_download(
        **config["checkpoint"],
        allow_patterns=[
            "model_index.json",
            "feature_extractor/*.json",
            "scheduler/*.json",
            "image_encoder/*",
            "unet/*",
            "vae/*",
        ],
    )
    return StableDiffusionImageVariationPipeline.from_pretrained(
        weights,
        torch_dtype=torch.float16,
        local_files_only=True,
        use_safetensors=False,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)


@torch.inference_mode()
def generate(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = PREPROCESS(source.convert("RGB")).unsqueeze(0)
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    variation = pipe(image=image, generator=generator, **sampling).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    variation.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        generate,
        CONFIG,
        __doc__,
        prompt_required=False,
    )
