"""Generate images with the Stable Cascade prior and decoder."""

from pathlib import Path

import torch
from diffusers import (
    DDPMWuerstchenScheduler,
    StableCascadeDecoderPipeline,
    StableCascadePriorPipeline,
    StableCascadeUNet,
)
from diffusers.pipelines.deprecated.wuerstchen import PaellaVQModel
from huggingface_hub import snapshot_download
from transformers import CLIPTextModelWithProjection, CLIPTokenizerFast

from tianyi.models.text_to_image import run_cli


class StableCascade:
    def __init__(self, prior, decoder):
        self.prior = prior
        self.decoder = decoder

    def __call__(
        self,
        prompt,
        *,
        generator,
        negative_prompt,
        decoder_steps,
        decoder_guidance_scale,
        **prior_sampling,
    ):
        # Both stages draw from PyTorch's default streams in the released workflow.
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(generator.initial_seed())
            embeddings = self.prior(
                prompt=prompt, negative_prompt=negative_prompt, **prior_sampling
            ).image_embeddings
            return self.decoder(
                prompt=prompt,
                image_embeddings=embeddings.to(torch.float16),
                negative_prompt=negative_prompt,
                guidance_scale=decoder_guidance_scale,
                num_inference_steps=decoder_steps,
                output_type="pil",
            )


def load_pipeline(config):
    prior_snapshot = snapshot_download(**config["prior"])
    decoder_snapshot = snapshot_download(**config["decoder"])
    prior = StableCascadePriorPipeline.from_pretrained(
        prior_snapshot,
        variant="bf16",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
    )
    weights = {
        "variant": "bf16",
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    decoder = StableCascadeDecoderPipeline(
        decoder=StableCascadeUNet.from_pretrained(
            decoder_snapshot, subfolder="decoder", **weights
        ),
        tokenizer=CLIPTokenizerFast.from_pretrained(
            decoder_snapshot, subfolder="tokenizer", local_files_only=True
        ),
        text_encoder=CLIPTextModelWithProjection.from_pretrained(
            decoder_snapshot, subfolder="text_encoder", **weights
        ),
        scheduler=DDPMWuerstchenScheduler.from_pretrained(
            decoder_snapshot, subfolder="scheduler", local_files_only=True
        ),
        vqgan=PaellaVQModel.from_pretrained(
            decoder_snapshot, subfolder="vqgan", **weights
        ),
        latent_dim_scale=StableCascadeDecoderPipeline.load_config(decoder_snapshot)[
            "latent_dim_scale"
        ],
    )
    prior.enable_model_cpu_offload()
    decoder.enable_model_cpu_offload()
    return StableCascade(prior, decoder)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
