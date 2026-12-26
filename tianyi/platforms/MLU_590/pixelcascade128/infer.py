"""Generate images with PixelCascade128 Stage C LoRA on MLU590."""

import json
import sys
from pathlib import Path

import torch

from tianyi.models.modelscope_files import download_files
from tianyi.models.pixelcascade128.lora import merge_lora
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/pixelcascade128/config.json"


class PixelCascade:
    def __init__(self, prior, decoder, config):
        self.prior = prior
        self.decoder = decoder
        self.config = config

    def __call__(self, prompt, *, generator):
        negative = self.config["negative_prompt"]
        embeddings = self.prior(
            prompt=prompt,
            negative_prompt=negative,
            generator=generator,
            **self.config["prior_sampling"],
        ).image_embeddings
        self.prior.maybe_free_model_hooks()

        decoder_generator = torch.Generator("cpu").manual_seed(generator.initial_seed())
        return self.decoder(
            prompt=prompt,
            image_embeddings=embeddings.to(device="mlu:0", dtype=torch.bfloat16),
            negative_prompt=negative,
            generator=decoder_generator,
            output_type="pil",
            **self.config["decoder_sampling"],
        )


def load_pipeline(_config):
    from diffusers import StableCascadeDecoderPipeline, StableCascadePriorPipeline
    from diffusers.loaders.single_file_utils import (
        convert_stable_cascade_unet_single_file_to_diffusers,
    )
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    config = json.loads(CONFIG.read_text())
    prior_dir = download_files(**config["prior"])
    decoder_dir = download_files(**config["decoder"])
    adapter = hf_hub_download(**config["lora"])
    options = {
        "variant": "bf16",
        "torch_dtype": torch.bfloat16,
        "local_files_only": True,
    }
    prior = StableCascadePriorPipeline.from_pretrained(prior_dir, **options)
    stage = load_file(decoder_dir / "stage_c_bf16.safetensors")
    clip = load_file(prior_dir / "text_encoder/model.bf16.safetensors")
    merge_lora(stage, clip, adapter)
    prior.prior.load_state_dict(
        convert_stable_cascade_unet_single_file_to_diffusers(stage)
    )
    prior.text_encoder.load_state_dict(clip)
    del stage, clip

    decoder = StableCascadeDecoderPipeline.from_pretrained(decoder_dir, **options)
    prior.enable_model_cpu_offload(device="mlu", gpu_id=0)
    decoder.enable_model_cpu_offload(device="mlu", gpu_id=0)
    return PixelCascade(prior, decoder, config)


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.utils import import_utils

    import_utils._xformers_available = False
    torch.set_num_threads(4)
    set_precision()
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
