"""Apply the archived editing prefix and sample the Klein LoRA with a CPU seed."""

from PIL import Image

from tianyi.models.diffusers_img2img import sample_image
from tianyi.models.flux2_klein.model import load_pipeline


def load_prefixed_lora(config, *, device=None, offload_device=None, cpu_threads=None):
    pipe = load_pipeline(
        config, device=device, offload_device=offload_device, cpu_threads=cpu_threads
    )
    return pipe, config["prompt_prefix"]


def edit(model, request, sampling, *, thumbnail=False):
    pipe, prefix = model
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    if thumbnail:
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        sampling = dict(sampling, width=image.width, height=image.height)
    request = dict(request, prompt=f"{prefix} {request['prompt']}")
    sample_image(pipe, request, sampling, image, generator_device="cpu")
