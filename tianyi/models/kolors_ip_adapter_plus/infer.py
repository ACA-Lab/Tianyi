"""Generate with the native Kolors IP-Adapter Plus pipeline."""

from functools import lru_cache
from pathlib import Path

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler
from huggingface_hub import snapshot_download
from kolors.models.modeling_chatglm import ChatGLMModel
from kolors.models.unet_2d_condition import UNet2DConditionModel
from kolors.pipelines.pipeline_stable_diffusion_xl_chatglm_256_ipadapter import (
    StableDiffusionXLPipeline,
)
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from tianyi.models.image_to_image import run_cli
from tianyi.models.kolors.tokenizer import KolorsTokenizer


def load_pipeline(config):
    torch.set_num_threads(4)
    base = Path(snapshot_download(**config["base"]))
    adapter = Path(snapshot_download(**config["adapter"]))
    fp16 = {"variant": "fp16", "torch_dtype": torch.float16, "local_files_only": True}
    pipe = StableDiffusionXLPipeline(
        vae=AutoencoderKL.from_pretrained(
            base / "vae",
            variant="fp16",
            torch_dtype=torch.float32,
            local_files_only=True,
        ).float(),
        text_encoder=ChatGLMModel.from_pretrained(
            str(base / "text_encoder"), **fp16
        ).half(),
        tokenizer=KolorsTokenizer.from_pretrained(
            str(base / "tokenizer"), local_files_only=True
        ),
        scheduler=EulerDiscreteScheduler.from_pretrained(
            base / "scheduler", local_files_only=True
        ),
        unet=UNet2DConditionModel.from_pretrained(base / "unet", **fp16).half(),
        image_encoder=CLIPVisionModelWithProjection.from_pretrained(
            adapter / "image_encoder",
            torch_dtype=torch.float16,
            ignore_mismatched_sizes=True,
            local_files_only=True,
        ).half(),
        feature_extractor=CLIPImageProcessor(size=336, crop_size=336),
        force_zeros_for_empty_prompt=False,
    ).to("cuda")
    pipe.enable_model_cpu_offload()
    pipe.unet.text_encoder_hid_proj = pipe.unet.encoder_hid_proj
    pipe.load_ip_adapter(
        str(adapter), subfolder="", weight_name=["ip_adapter_plus_general.bin"]
    )
    pipe.vae.config.force_upcast = True
    pipe.set_ip_adapter_scale([0.5])
    return pipe


@lru_cache(maxsize=1)
def reference_image(path):
    with Image.open(path) as image:
        return image.convert("RGB").resize((512, 512))


@torch.inference_mode()
def generate(pipe, request, sampling):
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image = pipe(
        prompt=request["prompt"],
        ip_adapter_image=[reference_image(request["image"])],
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        **sampling,
    ).images[0]
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
