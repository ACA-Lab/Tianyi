"""Generate images with the released Würstchen decoder and prior."""

from pathlib import Path

import torch
from diffusers import (
    WuerstchenCombinedPipeline,
    WuerstchenDecoderPipeline,
    WuerstchenPriorPipeline,
)
from diffusers.pipelines.wuerstchen import (
    PaellaVQModel,
    WuerstchenDiffNeXt,
    WuerstchenPrior,
)
from huggingface_hub import snapshot_download
from transformers import CLIPTextModel

from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    decoder_snapshot = snapshot_download(**config["decoder"])
    prior_snapshot = snapshot_download(**config["prior"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    decoder = WuerstchenDecoderPipeline.from_pretrained(
        decoder_snapshot,
        decoder=WuerstchenDiffNeXt.from_pretrained(
            decoder_snapshot, subfolder="decoder", **options
        ),
        vqgan=PaellaVQModel.from_pretrained(
            decoder_snapshot, subfolder="vqgan", **options
        ),
        text_encoder=CLIPTextModel.from_pretrained(
            decoder_snapshot, subfolder="text_encoder", **options
        ),
        **options,
    )
    prior = WuerstchenPriorPipeline.from_pretrained(
        prior_snapshot,
        prior=WuerstchenPrior.from_pretrained(
            prior_snapshot, subfolder="prior", **options
        ),
        text_encoder=CLIPTextModel.from_pretrained(
            prior_snapshot, subfolder="text_encoder", **options
        ),
        **options,
    )
    return WuerstchenCombinedPipeline(
        tokenizer=decoder.tokenizer,
        text_encoder=decoder.text_encoder,
        decoder=decoder.decoder,
        scheduler=decoder.scheduler,
        vqgan=decoder.vqgan,
        prior_tokenizer=prior.tokenizer,
        prior_text_encoder=prior.text_encoder,
        prior_prior=prior.prior,
        prior_scheduler=prior.scheduler,
    ).to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
