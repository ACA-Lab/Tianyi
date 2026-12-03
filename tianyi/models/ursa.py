"""Build the URSA pipeline from the four components in its model index."""

from pathlib import Path

import torch
from diffnext.models.autoencoders.autoencoder_vq_cosmos3d import AutoencoderVQCosmos3D
from diffnext.models.transformers.transformer_ursa import URSATransformer3DModel
from diffnext.pipelines import URSAPipeline
from diffnext.schedulers.scheduling_dfm import KineticOptimalScheduler
from huggingface_hub import snapshot_download
from transformers import Qwen2TokenizerFast


def load_ursa(config):
    model = Path(snapshot_download(**config["checkpoint"]))
    return URSAPipeline(
        transformer=URSATransformer3DModel.from_pretrained(
            model / "transformer", torch_dtype=torch.float16
        ),
        scheduler=KineticOptimalScheduler.from_pretrained(model / "scheduler"),
        tokenizer=Qwen2TokenizerFast.from_pretrained(model / "tokenizer"),
        vae=AutoencoderVQCosmos3D.from_pretrained(
            model / "vae", torch_dtype=torch.float16
        ),
    )
