"""Generate images with Meissonic's discrete-token pipeline."""

from pathlib import Path

import torch
from diffusers import VQModel
from huggingface_hub import snapshot_download
from tianyi_meissonic.checkpoint_scheduler import Scheduler
from tianyi_meissonic.checkpoint_transformer import Transformer2DModel
from tianyi_meissonic.pipeline import Pipeline, _prepare_latent_image_ids
from transformers import CLIPTokenizer

from tianyi.models.meissonic.openclip import load_text_encoder
from tianyi.models.text_to_image import run_cli


class DownsampledTransformer(Transformer2DModel):
    """Align positional IDs to the transformer's two-fold downsampling."""

    def forward(self, hidden_states, *, img_ids, **kwargs):
        height, width = hidden_states.shape[-2:]
        if img_ids.shape[-2] != (height // 2) * (width // 2):
            img_ids = _prepare_latent_image_ids(
                hidden_states.shape[0],
                height,
                width,
                hidden_states.device,
                img_ids.dtype,
            )
        return super().forward(hidden_states=hidden_states, img_ids=img_ids, **kwargs)


def load_pipeline(config, *, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    return Pipeline(
        vqvae=VQModel.from_pretrained(snapshot, subfolder="vqvae", **options),
        tokenizer=CLIPTokenizer.from_pretrained(
            snapshot, subfolder="tokenizer", local_files_only=True
        ),
        text_encoder=load_text_encoder(config),
        transformer=DownsampledTransformer.from_pretrained(
            snapshot, subfolder="transformer", **options
        ),
        scheduler=Scheduler.from_pretrained(
            snapshot, subfolder="scheduler", local_files_only=True
        ),
    ).to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
