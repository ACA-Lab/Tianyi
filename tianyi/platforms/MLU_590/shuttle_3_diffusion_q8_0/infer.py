"""Generate images with Shuttle 3 Diffusion Q8_0 on MLU590."""

from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
from diffusers.models.transformers.transformer_flux import FluxPosEmbed
from diffusers.quantizers.gguf.utils import GGUFLinear, dequantize_gguf_tensor
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

_native_rope = FluxPosEmbed.forward


def cpu_rope(self, ids):
    return tuple(table.to(ids.device) for table in _native_rope(self, ids.cpu()))


def materialize_linears(transformer):
    # Preserve the native Q8_0 FP16 dequantization before the BF16 cast.
    for name, layer in list(transformer.named_modules()):
        if isinstance(layer, GGUFLinear):
            with init_empty_weights():
                dense = torch.nn.Linear(
                    layer.in_features, layer.out_features, bias=layer.bias is not None
                )
            weight = dequantize_gguf_tensor(layer.weight).to(layer.compute_dtype)
            dense.weight = torch.nn.Parameter(weight.detach(), requires_grad=False)
            if layer.bias is not None:
                bias = layer.bias.detach().to(layer.compute_dtype)
                dense.bias = torch.nn.Parameter(bias, requires_grad=False)
            parent, _, child = name.rpartition(".")
            setattr(transformer.get_submodule(parent), child, dense)
    transformer.hf_quantizer = None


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
