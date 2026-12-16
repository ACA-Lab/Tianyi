"""Generate landscape clips with NOVA D48W1024 OSP480."""

from pathlib import Path

import torch
from diffnext.models.autoencoders.autoencoder_kl_opensora import AutoencoderKLOpenSora
from diffnext.models.text_encoders.phi import PhiEncoderModel
from diffnext.models.transformers.transformer_nova import NOVATransformer3DModel
from diffnext.pipelines import NOVAPipeline
from diffusers import DDPMScheduler
from huggingface_hub import snapshot_download
from transformers import CodeGenTokenizerFast

from tianyi.models.video_diffusion import run_cli


def load_nova(config):
    model = Path(snapshot_download(**config["checkpoint"]))
    return NOVAPipeline(
        transformer=NOVATransformer3DModel.from_pretrained(
            model / "transformer", torch_dtype=torch.float16
        ),
        text_encoder=PhiEncoderModel.from_pretrained(
            model / "text_encoder", torch_dtype=torch.float16
        ),
        tokenizer=CodeGenTokenizerFast.from_pretrained(model / "tokenizer"),
        vae=AutoencoderKLOpenSora.from_pretrained(
            model / "vae", torch_dtype=torch.float16
        ),
        scheduler=DDPMScheduler.from_pretrained(model / "scheduler"),
    )


if __name__ == "__main__":
    # NOVA returns one flat list of PIL frames for the prompt.
    run_cli(load_nova, Path(__file__).with_name("config.json"), flat_frames=True)
