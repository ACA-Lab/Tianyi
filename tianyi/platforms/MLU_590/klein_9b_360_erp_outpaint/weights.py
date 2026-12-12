"""Apply the panorama LoRA to the scaled FP8 Klein checkpoint on MLU."""

import json
import zlib

import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from diffusers.loaders.single_file_utils import (
    convert_flux2_transformer_checkpoint_to_diffusers,
    convert_ldm_vae_checkpoint,
)
from safetensors import safe_open
from safetensors.torch import load_file


def decode_e4m3(raw):
    bits = raw.to(torch.int32)
    exponent = (bits >> 3) & 15
    mantissa = bits & 7
    two = torch.tensor(2.0, device=raw.device, dtype=torch.float32)
    value = torch.where(
        exponent == 0,
        mantissa.float() * (2**-9),
        (1 + mantissa.float() / 8) * torch.pow(two, exponent.float() - 7),
    )
    value = torch.where((bits & 128) != 0, -value, value)
    value = torch.where(
        (bits & 127) == 127, torch.full_like(value, float("nan")), value
    )
    return value.to(torch.bfloat16)


def requantize(weight, seed):
    # Comfy recalculates the FP8 scale after adding the LoRA delta in FP16.
    scale = weight.abs().amax().float() / 448
    limits = torch.finfo(weight.dtype)
    scale = 1 / (1 / scale).clamp(limits.min, limits.max)
    scaled = weight * (1 / scale).to(weight.dtype)
    magnitude = scaled.abs()
    exponent = (torch.floor(torch.log2(magnitude)) + 7).clamp(0, 15)
    normal = exponent != 0
    two = torch.tensor(2.0, device=weight.device, dtype=weight.dtype)
    step = torch.pow(two, exponent - 7)
    mantissa = torch.where(normal, (magnitude / step - 1) * 8, magnitude / (2**-9))
    generator = torch.Generator(device=weight.device).manual_seed(seed)
    noise = torch.randint(
        0,
        256,
        mantissa.shape,
        dtype=torch.int32,
        device=weight.device,
        generator=generator,
    ).to(torch.uint8)
    mantissa += noise.to(weight.dtype) * (1 / 256)
    mantissa = mantissa.floor() / 8
    sign = torch.where(magnitude == 0, 0, torch.sign(scaled))
    value = sign * torch.where(normal, step * (1 + mantissa), (2**-6) * mantissa)
    return value.clamp(-448, 448).to(torch.bfloat16), scale


class ScaledLinear(torch.nn.Module):
    def __init__(self, layer, scale):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
        self.register_buffer("scale", scale)

    def forward(self, x):
        # The A100 workflow widens FP8 weights and leaves activations in BF16.
        return F.linear(x, self.weight * self.scale.to(x.dtype), self.bias)


def load_transformer(path, adapter, config, strength):
    lora = load_file(adapter)
    weights, scales = {}, {}
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        layers = json.loads(checkpoint.metadata()["_quantization_metadata"])["layers"]
        for key in sorted(checkpoint.keys()):
            if key.endswith((".weight_scale", ".input_scale")):
                continue
            name = key.removesuffix(".weight")
            raw = checkpoint.get_tensor(key)
            scale = None
            if name in layers:
                value = decode_e4m3(raw.view(torch.uint8).to("mlu:0"))
                scale = checkpoint.get_tensor(name + ".weight_scale").to("mlu:0")
            else:
                value = raw.to("mlu:0")

            prefix = f"diffusion_model.{name}.lora_"
            if prefix + "A.weight" in lora:
                a = lora.pop(prefix + "A.weight").to("mlu:0", torch.float32)
                b = lora.pop(prefix + "B.weight").to("mlu:0", torch.float32)
                dense = value.half()
                if scale is not None:
                    dense = dense * scale.half()
                dense += (strength * torch.mm(b, a)).half()
                if scale is not None:
                    seed = zlib.crc32(f"diffusion_model.{key}".encode())
                    value, scale = requantize(dense, seed)
                else:
                    value = dense.to(torch.bfloat16)

            # Split fused QKV after patching so Q, K and V share the original scale.
            converted = convert_flux2_transformer_checkpoint_to_diffusers({key: value})
            weights.update(converted)
            if scale is not None:
                for target in converted:
                    scales[target.removesuffix(".weight")] = scale

    if lora:
        raise ValueError(f"Unused panorama LoRA keys: {sorted(lora)}")
    with init_empty_weights():
        model = Flux2Transformer2DModel.from_config(config).to(dtype=torch.bfloat16)
    model.load_state_dict(weights, assign=True)
    for name, scale in scales.items():
        model.set_submodule(name, ScaledLinear(model.get_submodule(name), scale))
    return model.eval()


def load_vae(path, config):
    state = {}
    for name, tensor in load_file(path).items():
        if name.startswith(("encoder.quant_conv.", "decoder.post_quant_conv.")):
            name = name.split(".", 1)[1]
        state[name] = tensor
    converted = convert_ldm_vae_checkpoint(state, config)
    converted.update({k: v for k, v in state.items() if k.startswith("bn.")})
    vae = AutoencoderKLFlux2.from_config(config)
    vae.load_state_dict(converted)
    return vae.eval().to("mlu:0", torch.bfloat16)
