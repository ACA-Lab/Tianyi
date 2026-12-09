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


def _linear_nf4(x, packed, state, codebook, bias):
    outputs, inputs = state.shape
    if (
        not x.numel()
        or x.requires_grad
        or x.dtype != torch.bfloat16
        or packed.dtype != torch.uint8
        or inputs % 64
        or packed.numel() != outputs * inputs // 2
        or state.absmax.numel() != outputs * inputs // 64
        or state.absmax.dtype != torch.float32
        or codebook.dtype != torch.float32
        or codebook.shape != (16,)
        or not packed.device == state.absmax.device == codebook.device == x.device
    ):
        raise ValueError("Expected packed block-64 NF4 weights and BF16 activations")
    if bias is not None and (
        bias.shape != (outputs,) or bias.dtype != x.dtype or bias.device != x.device
    ):
        raise ValueError("Invalid NF4 bias")

    packed = packed.reshape(outputs, inputs // 2)
    scales = state.absmax.reshape(outputs, inputs // 64)
    vector = x.numel() == inputs
    codebook = codebook.to(torch.bfloat16) if vector else codebook
    result = []
    for start in range(0, outputs, 1024):
        stop = min(start + 1024, outputs)
        values = packed[start:stop].to(torch.int32)
        codes = (
            torch.stack((values >> 4, values & 15), dim=-1).flatten().to(torch.int64)
        )
        weights = codebook.index_select(0, codes).reshape(stop - start, -1, 64)
        scale = scales[start:stop, :, None]
        bias_slice = None if bias is None else bias[start:stop]
        if vector:
            weights = (weights * scale.to(torch.bfloat16)).reshape(stop - start, inputs)
            tile = _gemv(x, weights)
            if bias_slice is not None:
                tile = tile + bias_slice
        else:
            weights = (weights * scale).reshape(stop - start, inputs).to(torch.bfloat16)
            tile = F.linear(x, weights, bias_slice)
        result.append(tile)
    return torch.cat(result, dim=-1)


def _install_single_quant_ops():
    import bitsandbytes as bnb

    original_matmul = bnb.matmul_4bit
    original_to = bnb.nn.Params4bit.to
    canonical = bnb.functional.get_4bit_type("nf4", device="cpu")

    def transfer(weight, *args, **kwargs):
        moved = original_to(weight, *args, **kwargs)
        if weight.bnb_quantized:
            if moved.dtype != torch.uint8 or moved.quant_state is None:
                raise RuntimeError("Offload changed the packed NF4 representation")
            moved.bnb_quantized = True
        return moved

    def matmul(activation, packed, quant_state, out=None, bias=None):
        if activation.device.type != "mlu":
            return original_matmul(activation, packed, quant_state, out=out, bias=bias)
        if (
            out is not None
            or quant_state is None
            or quant_state.nested
            or quant_state.quant_type != "nf4"
            or quant_state.blocksize != 64
            or quant_state.dtype != torch.bfloat16
            or len(quant_state.shape) != 2
            or quant_state.shape[1] != activation.shape[-1]
        ):
            raise ValueError("Expected the original single-quantized NF4 checkpoint")
        vector = activation.numel() == activation.shape[-1]
        table = quant_state.code if vector else canonical.to(activation.device)
        return _linear_nf4(activation, packed, quant_state, table, bias)

    bnb.matmul_4bit = matmul
    bnb.nn.Params4bit.to = transfer


def _install_device_map(quantizer, *, double_quant):
    original = quantizer.update_device_map

    @wraps(original)
    def update_device_map(self, device_map):
        config = self.quantization_config
        if not (
            self.pre_quantized
            and config.load_in_4bit
            and not config.load_in_8bit
            and config.bnb_4bit_quant_type == "nf4"
            and config.bnb_4bit_use_double_quant == double_quant
            and config.bnb_4bit_quant_storage == torch.uint8
            and config.bnb_4bit_compute_dtype == torch.bfloat16
        ):
            raise ValueError(
                "The MLU loader requires the checkpoint's prequantized BF16 NF4 layout"
            )
        if device_map is None:
            device_map = {"": f"mlu:{torch.mlu.current_device()}"}
        return original(self, device_map)

    quantizer.update_device_map = update_device_map


def install(*, double_quant=True):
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

    if double_quant:
        _install_ops()
    else:
        _install_single_quant_ops()
    _install_device_map(BnB4BitDiffusersQuantizer, double_quant=double_quant)
    _install_device_map(Bnb4BitHfQuantizer, double_quant=double_quant)
    hf_bnb._validate_bnb_cuda_backend_availability = validate_backend


def load_qwen_image_edit(config):
    from diffusers import DiffusionPipeline

    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    install()
    pipe = DiffusionPipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload(device="mlu")
    return pipe
