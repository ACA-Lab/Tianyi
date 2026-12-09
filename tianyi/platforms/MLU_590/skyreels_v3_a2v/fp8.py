"""Move the original TorchAO FP8 weights between CPU and MLU."""

from functools import partial
from weakref import ref

import torch
from torchao.dtypes import AffineQuantizedTensor


def _move(weight, device):
    impl = weight.tensor_impl
    # Keep the exact E4M3FN bytes when moving the packed storage.
    data = impl.float8_data.view(torch.uint8).to(device).view(torch.float8_e4m3fn)
    scale = impl.scale.to(device)
    _, impl_metadata = impl.__tensor_flatten__()
    packed = type(impl).__tensor_unflatten__(
        {"float8_data": data, "scale": scale}, impl_metadata, impl.shape, None
    )
    _, metadata = weight.__tensor_flatten__()
    return type(weight).__tensor_unflatten__(
        {"tensor_impl": packed}, metadata, weight.shape, weight.stride()
    )


def _decode(data, scale, table, output_dtype=None):
    if output_dtype not in (None, torch.bfloat16):
        raise ValueError("SkyReels FP8 projection uses BF16")
    indices = data.view(torch.uint8).reshape(-1).to(torch.int32)
    values = torch.ops.aten.index_select.default(table, 0, indices).reshape(data.shape)
    return values * scale[:, None]


def _move_group(module_ref, table, device):
    module = module_ref()
    device = torch.device(device)
    linears = [
        layer
        for layer in module.modules()
        if isinstance(layer, torch.nn.Linear)
        and isinstance(layer.weight, AffineQuantizedTensor)
    ]
    for layer in linears:
        if "dequantize" in vars(layer.weight):
            del layer.weight.dequantize

    def convert(tensor):
        if isinstance(tensor, AffineQuantizedTensor):
            return tensor if tensor.device == device else _move(tensor, device)
        return tensor.to(device)

    module._apply(convert)
    if device.type == "mlu":
        for layer in linears:
            impl = layer.weight.tensor_impl
            layer.weight.dequantize = partial(
                _decode, impl.float8_data, impl.scale, table
            )
    return module


def quantize_for_offload(quantize, model, config, *, device):
    quantize(model, config, device="cpu")
    codes = torch.arange(256, dtype=torch.uint8, device="cpu")
    table = codes.view(torch.float8_e4m3fn).to(torch.bfloat16).to(device)
    groups = (
        model,
        model.text_embedding,
        model.time_embedding,
        model.time_projection,
        model.img_emb,
        model.audio_proj,
        model.head,
        *model.blocks,
    )
    for module in groups:
        module.to = partial(_move_group, ref(module), table)
