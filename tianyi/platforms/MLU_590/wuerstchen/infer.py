"""Generate a Würstchen image on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/wuerstchen/config.json"


def load_pipeline(config):
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from diffusers import DDPMWuerstchenScheduler, WuerstchenCombinedPipeline
    from diffusers.pipelines.deprecated.wuerstchen import (
        PaellaVQModel,
        WuerstchenDiffNeXt,
        WuerstchenPrior,
    )
    from huggingface_hub import snapshot_download
    from transformers import CLIPTextModel, CLIPTokenizerFast

    set_precision()
    prior = Path(snapshot_download(**config["prior"]))
    decoder = Path(snapshot_download(**config["decoder"]))

    # Load components directly because the two model indexes still import wuerstchen.
    return WuerstchenCombinedPipeline(
        tokenizer=CLIPTokenizerFast.from_pretrained(decoder / "tokenizer"),
        text_encoder=CLIPTextModel.from_pretrained(
            decoder / "text_encoder", torch_dtype=torch.float16
        ),
        decoder=WuerstchenDiffNeXt.from_pretrained(
            decoder / "decoder", torch_dtype=torch.float16
        ),
        scheduler=DDPMWuerstchenScheduler.from_pretrained(decoder / "scheduler"),
        vqgan=PaellaVQModel.from_pretrained(
            decoder / "vqgan", torch_dtype=torch.float16
        ),
        prior_tokenizer=CLIPTokenizerFast.from_pretrained(prior / "tokenizer"),
        prior_text_encoder=CLIPTextModel.from_pretrained(
            prior / "text_encoder", torch_dtype=torch.float16
        ),
        prior_prior=WuerstchenPrior.from_pretrained(
            prior / "prior", torch_dtype=torch.float16
        ),
        prior_scheduler=DDPMWuerstchenScheduler.from_pretrained(prior / "scheduler"),
    ).to("mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
