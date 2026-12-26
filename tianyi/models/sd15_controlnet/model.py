"""Build a ControlNet pipeline from the scored SD 1.5 checkpoint and metadata."""

import json
from pathlib import Path

import torch
from diffusers import ControlNetModel
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.modelscope_files import download_files


def load_pipeline(
    config, *, pipeline_class, scheduler_class, configure_offload=None, variant=None
):
    source = json.loads(Path(__file__).with_name("base.json").read_text())
    base = download_files(**source["base"])
    metadata = snapshot_download(**source["config"])
    control = ControlNetModel.from_pretrained(
        config["repo_id"],
        revision=config["revision"],
        variant=variant,
        torch_dtype=torch.float16,
        use_safetensors=True,
    )
    pipe = pipeline_class.from_single_file(
        str(base / "v1-5-pruned-emaonly.safetensors"),
        config=metadata,
        original_config_file=str(base / "v1-inference.yaml"),
        controlnet=control,
        torch_dtype=torch.float16,
        safety_checker=None,
        feature_extractor=None,
        local_files_only=True,
    )
    pipe.scheduler = scheduler_class.from_config(pipe.scheduler.config)
    if configure_offload is None:
        pipe.enable_model_cpu_offload()
    else:
        configure_offload(pipe)
    return pipe


def resized_rgb(image, sampling):
    return image.convert("RGB").resize((sampling["width"], sampling["height"]))


@torch.inference_mode()
def edit(pipe, request, sampling, *, extra_inputs=None, prepare_image=resized_rgb):
    with Image.open(request["image"]) as source:
        image = prepare_image(source, sampling)
    controls = extra_inputs(image) if extra_inputs else {}
    generator = torch.Generator("cpu").manual_seed(request["seed"])
    result = pipe(
        prompt=request["prompt"],
        image=image,
        generator=generator,
        **controls,
        **sampling,
    ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)
