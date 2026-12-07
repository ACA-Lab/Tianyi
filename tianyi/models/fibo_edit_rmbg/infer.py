"""Extract a foreground RGBA image and its raw alpha matte with FIBO Edit RMBG."""

from pathlib import Path

import torch
from diffusers import BriaFiboEditPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, offload_device=None):
    folder = download_files(**config["checkpoint"])
    pipe = BriaFiboEditPipeline.from_pretrained(
        folder, torch_dtype=torch.bfloat16, local_files_only=True
    )
    options = {} if offload_device is None else {"device": offload_device}
    pipe.enable_model_cpu_offload(**options)
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling, *, generator_device="cuda"):
    with Image.open(request["image"]) as original:
        source = original.convert("RGB")
    matte = pipe(
        image=source,
        prompt={"edit_instruction": sampling["instruction"]},
        num_inference_steps=sampling["num_inference_steps"],
        guidance_scale=sampling["guidance_scale"],
        generator=torch.Generator(generator_device).manual_seed(request["seed"]),
    ).images[0]
    source.putalpha(matte.convert("L").resize(source.size))
    output = Path(request["output"])
    output.parent.mkdir(exist_ok=True, parents=True)
    source.save(output)
    auxiliary = output.parent / "alpha_mattes"
    auxiliary.mkdir(exist_ok=True)
    matte.save(auxiliary / output.with_suffix(".png").name)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
