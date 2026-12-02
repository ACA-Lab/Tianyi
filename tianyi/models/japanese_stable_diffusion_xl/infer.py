"""Generate images with the Japanese SDXL text encoder and author pipeline."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from diffusers.utils.dynamic_modules_utils import get_class_from_dynamic_module
from huggingface_hub import snapshot_download
from transformers import CLIPTextModelWithProjection, T5Tokenizer

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    root = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    author_pipeline = get_class_from_dynamic_module(
        root,
        "pipeline_japanese_stable_diffusion_xl.py",
        class_name="JapaneseStableDiffusionXLPipeline",
        local_files_only=True,
    )

    class JapanesePipeline(author_pipeline):
        # The author's Diffusers 0.23 validator predates the two IP-Adapter inputs.
        def check_inputs(
            self,
            prompt,
            prompt_2,
            height,
            width,
            callback_steps,
            negative_prompt=None,
            negative_prompt_2=None,
            prompt_embeds=None,
            negative_prompt_embeds=None,
            pooled_prompt_embeds=None,
            negative_pooled_prompt_embeds=None,
            ip_adapter_image=None,
            ip_adapter_image_embeds=None,
            callback_on_step_end_tensor_inputs=None,
        ):
            if prompt_2 is not None or negative_prompt_2 is not None:
                raise ValueError("Japanese SDXL accepts one text encoder prompt.")
            if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
                raise ValueError("Japanese SDXL has no IP-Adapter.")
            StableDiffusionXLPipeline.check_inputs(
                self,
                prompt,
                None,
                height,
                width,
                callback_steps,
                negative_prompt,
                None,
                prompt_embeds,
                negative_prompt_embeds,
                pooled_prompt_embeds,
                negative_pooled_prompt_embeds,
                None,
                None,
                callback_on_step_end_tensor_inputs,
            )

    weights = {
        "variant": "fp16",
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    vae = Float32Decoder.from_pretrained(root, subfolder="vae", **weights)
    vae.float()
    vae.register_to_config(force_upcast=False)
    pipe = JapanesePipeline(
        vae=vae,
        unet=UNet2DConditionModel.from_pretrained(root, subfolder="unet", **weights),
        text_encoder=CLIPTextModelWithProjection.from_pretrained(
            root, subfolder="text_encoder", **weights
        ),
        tokenizer=T5Tokenizer.from_pretrained(
            root, subfolder="tokenizer", local_files_only=True
        ),
        scheduler=PNDMScheduler.from_pretrained(
            root, subfolder="scheduler", local_files_only=True
        ),
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
