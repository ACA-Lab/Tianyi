"""Inpaint the predicted background of an RGB source using the original Kolors pipeline."""

from functools import partial
from pathlib import Path

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
from kolors.models.modeling_chatglm import ChatGLMModel
from kolors.models.tokenization_chatglm import ChatGLMTokenizer
from kolors.pipelines.pipeline_stable_diffusion_xl_chatglm_256_inpainting import (
    StableDiffusionXLInpaintPipeline,
)
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.rmbg2_masks.prepare import mask_path


class KolorsTokenizer(ChatGLMTokenizer):
    def _pad(self, *args, padding_side=None, **kwargs):
        # The tokenizer implements its own left padding; Transformers 4.51 passes this keyword.
        return super()._pad(*args, **kwargs)


class KolorsInpaintPipeline(StableDiffusionXLInpaintPipeline):
    def upcast_vae(self):
        self.vae.to(dtype=torch.float32)


def load_pipeline(config, device="cuda:0"):
    source = config["repo_id"]
    revision = config["revision"]
    options = {"revision": revision, "torch_dtype": torch.float16}
    encoder = ChatGLMModel.from_pretrained(
        source, subfolder="text_encoder", **options
    ).half()
    tokenizer = KolorsTokenizer.from_pretrained(
        source, subfolder="text_encoder", revision=revision
    )
    pipe = KolorsInpaintPipeline(
        text_encoder=encoder,
        tokenizer=tokenizer,
        vae=AutoencoderKL.from_pretrained(
            source, subfolder="vae", use_safetensors=True, **options
        ),
        unet=UNet2DConditionModel.from_pretrained(
            source, subfolder="unet", use_safetensors=True, **options
        ),
        scheduler=EulerDiscreteScheduler.from_pretrained(
            source, subfolder="scheduler", revision=revision
        ),
        add_watermarker=False,
    ).to(device)
    pipe.enable_attention_slicing()
    return pipe


@torch.inference_mode()
def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source, Image.open(mask_path(request)) as mask:
        result = pipe(
            image=source.convert("RGB"),
            mask_image=mask.convert("RGB"),
            prompt=request["prompt"],
            generator=torch.Generator("cpu").manual_seed(request["seed"]),
            **sampling,
        )
    path = Path(request["output"])
    path.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].convert("RGB").save(path)


def main(device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        edit,
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
