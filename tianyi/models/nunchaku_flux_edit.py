"""Load a native Nunchaku INT4 FLUX transformer with the frozen BF16 base components."""

import torch
from diffusers import AutoencoderKL
from huggingface_hub import hf_hub_download
from nunchaku import NunchakuFluxTransformer2dModel
from transformers import CLIPTextModel, T5EncoderModel


def load_flux(checkpoint, base, pipeline_class, *, device="cuda"):
    torch.set_num_threads(8)
    dtype = torch.bfloat16
    weight = hf_hub_download(**checkpoint)
    transformer = NunchakuFluxTransformer2dModel.from_pretrained(
        weight, device=device, torch_dtype=dtype
    )
    components = {}
    for name, cls in (
        ("text_encoder", CLIPTextModel),
        ("text_encoder_2", T5EncoderModel),
        ("vae", AutoencoderKL),
    ):
        components[name] = cls.from_pretrained(
            base,
            subfolder=name,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
        )
    return pipeline_class.from_pretrained(
        base,
        transformer=transformer,
        torch_dtype=dtype,
        local_files_only=True,
        **components,
    ).to(device)
