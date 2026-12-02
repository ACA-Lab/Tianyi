"""Run Juggernaut XL v9 on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import DDPMScheduler, StableDiffusionXLPipeline
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_encoder(folder, model_class):
    config = CLIPTextConfig.from_pretrained(folder, local_files_only=True)
    encoder = model_class(config).to(dtype=torch.float16)
    weights = load_file(str(folder / "model.fp16.safetensors"))
    # The published encoders include position IDs that Transformers treats as a nonpersistent buffer.
    positions = weights.pop("text_model.embeddings.position_ids", None)
    if positions is not None:
        encoder.text_model.embeddings.position_ids.copy_(positions)
    encoder.load_state_dict(weights, strict=True)
    return encoder


def load_pipeline(config, device="cuda:0"):
    snapshot = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    options = {
        "variant": "fp16",
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    vae = Float32Decoder.from_pretrained(snapshot, subfolder="vae", **options)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        snapshot,
        vae=vae,
        text_encoder=load_encoder(snapshot / "text_encoder", CLIPTextModel),
        text_encoder_2=load_encoder(
            snapshot / "text_encoder_2", CLIPTextModelWithProjection
        ),
        **options,
    ).to(device)
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    pipe.scheduler = DDPMScheduler.from_config(config["scheduler"])
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
