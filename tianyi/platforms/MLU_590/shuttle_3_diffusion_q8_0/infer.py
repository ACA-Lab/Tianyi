"""Generate images with Shuttle 3 Diffusion Q8_0 on MLU590."""

from pathlib import Path

import torch
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
from diffusers.models.transformers.transformer_flux import FluxPosEmbed
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.gguf_weights import materialize_linears
from tianyi.platforms.MLU_590.precision import set_precision

_native_rope = FluxPosEmbed.forward


def cpu_rope(self, ids):
    return tuple(table.to(ids.device) for table in _native_rope(self, ids.cpu()))


def load_pipeline(config):
    torch.set_num_threads(8)
    set_precision()
    FluxPosEmbed.forward = cpu_rope
    base = snapshot_download(**config["base"])
    transformer = FluxTransformer2DModel.from_single_file(
        hf_hub_download(**config["gguf"]),
        config=base,
        subfolder="transformer",
        torch_dtype=torch.bfloat16,
        quantization_config=GGUFQuantizationConfig(compute_dtype=torch.bfloat16),
        local_files_only=True,
    )
    materialize_linears(transformer)
    pipe = FluxPipeline.from_pretrained(
        base, transformer=transformer, torch_dtype=torch.bfloat16, local_files_only=True
    )
    # Keep offloaded weights in RAM across denoising steps.
    with torch.no_grad():
        for component in (
            pipe.vae,
            pipe.text_encoder,
            pipe.text_encoder_2,
            transformer,
        ):
            for parameter in component.parameters():
                parameter.data = parameter.detach().clone()
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/shuttle_3_diffusion_q8_0/config.json"
    )
    run_cli(load_pipeline, config, __doc__)
