"""Render 20 Shap-E views of a reference image on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.synthetic_depth import initial_noise

CONFIG = Path(__file__).resolve().parents[3] / "models/shap_e_img2img/config.json"


def load_pipeline(config):
    prepare_runtime()
    torch.set_num_threads(4)
    for module in ("bitsandbytes", "apex"):
        sys.modules[module] = None
    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    from diffusers import ShapEImg2ImgPipeline
    from diffusers.pipelines.shap_e.renderer import ShapERenderer

    checkpoint = config["checkpoint"]
    root = snapshot_download(
        checkpoint["pretrained_model_name_or_path"],
        revision=checkpoint["revision"],
        allow_patterns=["*.json", "*.fp16.safetensors", "shap_e_renderer/*.bin"],
        ignore_patterns=["renderer/*"],
    )
    # This revision stores the active renderer as a PyTorch checkpoint.
    renderer = ShapERenderer.from_pretrained(
        Path(root) / "shap_e_renderer", torch_dtype=torch.float16, use_safetensors=False
    )
    return ShapEImg2ImgPipeline.from_pretrained(
        root,
        shap_e_renderer=renderer,
        torch_dtype=torch.float16,
        variant=checkpoint["variant"],
        use_safetensors=True,
    ).to("mlu:0")


def reconstruct(pipe, request, sampling):
    from diffusers.pipelines.shap_e import pipeline_shap_e_img2img as pipeline

    from tianyi.models.shap_e_img2img.infer import reconstruct as render

    # Preserve the native draw and replace only the initial latent noise.
    draw = partial(initial_noise, pipeline.randn_tensor)
    with patch.object(pipeline, "randn_tensor", draw):
        render(pipe, request, sampling)


if __name__ == "__main__":
    run_cli(load_pipeline, reconstruct, CONFIG, __doc__, prompt_required=False)
