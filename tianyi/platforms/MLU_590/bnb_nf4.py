"""Run bitsandbytes 0.45.5 double-quantized NF4 inference on MLU."""

import math
from functools import wraps

import torch
from torch.nn import functional as F


def _decode_weight(packed, state, table, *, gemv):
    if (
        packed.dtype != torch.uint8
        or packed.ndim != 2
        or state.quant_type != "nf4"
        or state.blocksize != 64
        or not state.nested
        or state.dtype != torch.bfloat16
        or state.state2.blocksize != 256
    ):
        raise ValueError("Expected packed BF16 NF4 weights with nested quantization")
    elements = math.prod(state.shape)
    if elements != 2 * packed.numel() or state.absmax.numel() != (elements + 63) // 64:
        raise ValueError(
            "Packed NF4 weights and quantization scales have incompatible shapes"
        )

    nested = state.state2
    codes = state.absmax.flatten().to(torch.int64)
    factors = nested.absmax.flatten().repeat_interleave(256)[: codes.numel()]
    scales = nested.code.flatten().index_select(0, codes).mul(factors).add(state.offset)

    packed = packed.reshape(-1).to(torch.int32)
    nibbles = torch.stack((packed >> 4, packed & 15), dim=-1).flatten().to(torch.int64)
    values = table.flatten().index_select(0, nibbles)
    scales = scales.repeat_interleave(64)[:elements]
    if gemv:
        # The bitsandbytes GEMV rounds the table and scales before multiplying.
        values = values.to(torch.bfloat16)
        scales = scales.to(torch.bfloat16)
    return values.mul(scales).to(torch.bfloat16).reshape(state.shape)


def _gemv(vector, weights):
    rows, width = weights.shape
    activation = vector.reshape(-1)
    totals = torch.zeros((rows, 32), device=vector.device, dtype=torch.float32)
    # Match the BF16 products and FP32 accumulation order of the 32 CUDA lanes.
    for start in range(0, width, 1024):
        end = min(start + 1024, width)
        products = weights[:, start:end].mul(activation[start:end]).float()
        lanes = F.pad(products, (0, 1024 - (end - start))).reshape(rows, 32, 32)
        for column in lanes.unbind(dim=2):
            totals.add_(column)
    while totals.shape[-1] > 1:
        first, second = totals.chunk(2, dim=1)
        totals = first + second
    return totals.to(vector.dtype).reshape(*vector.shape[:-1], rows)


def _write_result(result, out):
    if out is None:
        return result
    if (out.shape, out.device, out.dtype) != (
        result.shape,
        result.device,
        result.dtype,
    ):
        raise ValueError("The NF4 output buffer must match the result")
    out.copy_(result)
    return out


def _install_ops():
    from bitsandbytes import functional as bnb

    original_dequantize = bnb.dequantize_4bit
    original_gemv = bnb.gemv_4bit
    canonical = bnb.get_4bit_type("nf4", device="cpu")

    def dequantize(
        A, quant_state=None, absmax=None, out=None, blocksize=64, quant_type="fp4"
    ):
        if A.device.type != "mlu":
            return original_dequantize(
                A, quant_state, absmax, out, blocksize, quant_type
            )
        if quant_state is None or absmax is not None:
            raise ValueError(
                "MLU NF4 dequantization requires a packed quantization state"
            )
        dense = _decode_weight(A, quant_state, canonical.to(A.device), gemv=False)
        dense = _write_result(dense, out)
        return dense.t() if A.shape[0] == 1 else dense

    def gemv(A, B, out=None, transposed_A=False, transposed_B=False, state=None):
        if A.device.type != "mlu":
            return original_gemv(A, B, out, transposed_A, transposed_B, state)
        if (
            state is None
            or A.device != B.device
            or A.dtype != torch.bfloat16
            or transposed_A
            or transposed_B
            or A.ndim not in (2, 3)
            or A.numel() != A.shape[-1]
            or A.shape[-1] != state.shape[-1]
            or A.shape[-1] % 64
        ):
            raise ValueError(
                "MLU NF4 GEMV requires one BF16 vector with a block-aligned width"
            )
        dense = _decode_weight(B, state, state.code, gemv=True)
        return _write_result(_gemv(A, dense), out)

    bnb.dequantize_4bit = dequantize
    bnb.gemv_4bit = gemv


def _install_device_map(quantizer):
    original = quantizer.update_device_map

    @wraps(original)
    def update_device_map(self, device_map):
        config = self.quantization_config
        if not (
            self.pre_quantized
            and config.load_in_4bit
            and not config.load_in_8bit
            and config.bnb_4bit_quant_type == "nf4"
            and config.bnb_4bit_use_double_quant
            and config.bnb_4bit_quant_storage == torch.uint8
            and config.bnb_4bit_compute_dtype == torch.bfloat16
        ):
            raise ValueError(
                "The MLU loader requires prequantized BF16 double-quantized NF4"
            )
        if device_map is None:
            device_map = {"": f"mlu:{torch.mlu.current_device()}"}
        return original(self, device_map)

    quantizer.update_device_map = update_device_map


def install():
    from diffusers.quantizers.bitsandbytes.bnb_quantizer import (
        BnB4BitDiffusersQuantizer,
    )
    from transformers.integrations import bitsandbytes as hf_bnb
    from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer

    if not torch.mlu.is_available() or torch.mlu.device_count() != 1:
        raise RuntimeError("NF4 inference requires one visible MLU")
    original_backend_check = hf_bnb._validate_bnb_cuda_backend_availability

    def validate_backend(raise_exception):
        if torch.mlu.is_available() and not torch.cuda.is_available():
            return True
        return original_backend_check(raise_exception)

    _install_ops()
    _install_device_map(BnB4BitDiffusersQuantizer)
    _install_device_map(Bnb4BitHfQuantizer)
    hf_bnb._validate_bnb_cuda_backend_availability = validate_backend


def load_qwen_image_edit(config):
    from diffusers import QwenImageEditPlusPipeline

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    install()
    pipe = QwenImageEditPlusPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload(device="mlu")
    return pipe
