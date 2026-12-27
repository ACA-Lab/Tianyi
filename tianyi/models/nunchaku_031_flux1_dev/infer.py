"""Generate images with Nunchaku 0.3.1 FLUX.1-dev."""

from pathlib import Path

import torch
from diffusers import AutoencoderKL, FluxPipeline
from huggingface_hub import snapshot_download
from transformers import CLIPTextModel, T5EncoderModel

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda", load_transformer=None):
    if load_transformer is None:
        from nunchaku import NunchakuFluxTransformer2dModel

        load_transformer = NunchakuFluxTransformer2dModel.from_pretrained

    torch.set_num_threads(8)
    source = snapshot_download(**config["quantized_transformer"])
    transformer = load_transformer(source, device=device, torch_dtype=torch.bfloat16)
    base = download_files(**config["base"])
    components = {}
    for name, module in (
        ("text_encoder", CLIPTextModel),
        ("text_encoder_2", T5EncoderModel),
        ("vae", AutoencoderKL),
    ):
        components[name] = module.from_pretrained(
            base / name,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
    pipe = FluxPipeline.from_pretrained(
        base,
        transformer=transformer,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        **components,
    )
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
