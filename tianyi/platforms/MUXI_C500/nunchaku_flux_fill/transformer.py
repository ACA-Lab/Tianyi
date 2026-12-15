"""Load Nunchaku FLUX V2 with MetaX INT4 projections and PyTorch attention."""

import json
import sys
from pathlib import Path
from types import ModuleType

import diffusers
import torch
import transformers
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file

from tianyi.platforms.MUXI_C500.nunchaku_flux_fill import ops

SOURCE = Path("/opt/tianyi/nunchaku-c500")


def read_checkpoint(path):
    if path.is_dir():
        config = json.loads((path / "config.json").read_text())
        state = load_file(path / "transformer_blocks.safetensors")
        state.update(load_file(path / "unquantized_layers.safetensors"))
        return config, state

    with safe_open(path, framework="pt") as weights:
        config = json.loads(weights.metadata()["config"])
        state = {name: weights.get_tensor(name) for name in weights.keys()}
    return config, state


class FluxTransformer:
    @staticmethod
    @torch.no_grad()
    def from_pretrained(path, *, device, torch_dtype=torch.bfloat16):
        from nunchaku.lora.flux.packer import NunchakuWeightPacker
        from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear
        from nunchaku.models.transformers import transformer_flux_v2 as flux

        config, state = read_checkpoint(Path(path))
        with init_empty_weights():
            model = flux.NunchakuFluxTransformer2DModelV2.from_config(config).to(
                torch_dtype
            )
            model._patch_model(precision="int4", rank=32)
        model.load_state_dict(flux.convert_flux_state_dict(state), assign=True)

        packer = NunchakuWeightPacker(bits=4)
        for layer in model.modules():
            if isinstance(layer, SVDQW4A4Linear):
                ops.prepare_svdq(layer, packer)
            elif isinstance(layer, AWQW4A16Linear):
                ops.prepare_awq(layer)
        return model.eval()


def install():
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    diffusers.utils.import_utils._flash_attn_available = False
    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False

    # The package initializers import the NVIDIA extension and unrelated model families.
    for name in (
        "nunchaku",
        "nunchaku.models",
        "nunchaku.models.transformers",
        "nunchaku.lora.flux",
    ):
        module = ModuleType(name)
        module.__path__ = [str(SOURCE.joinpath(*name.split(".")))]
        sys.modules[name] = module

    def attention_fp16(*args, **kwargs):
        raise NotImplementedError("C500 FLUX uses the SDPA processor")

    extension = ModuleType("nunchaku._C")
    extension.ops = ModuleType("nunchaku._C.ops")
    extension.ops.attention_fp16 = attention_fp16
    sys.modules[extension.__name__] = extension
    sys.modules[extension.ops.__name__] = extension.ops

    from nunchaku.models import attention
    from nunchaku.models.attention_processors import flux
    from nunchaku.models.linear import AWQW4A16Linear, SVDQW4A4Linear
    from nunchaku.models.transformers import transformer_flux_v2

    SVDQW4A4Linear.forward = ops.svdq_forward
    AWQW4A16Linear.forward = ops.awq_forward
    attention.fused_gelu_mlp = transformer_flux_v2.fused_gelu_mlp = ops.gelu_mlp
    flux.fused_qkv_norm_rottary = ops.qkv_rotary
    transformer_flux_v2.pack_rotemb = lambda rotary: rotary
    sys.modules["nunchaku"].NunchakuFluxTransformer2dModel = FluxTransformer
