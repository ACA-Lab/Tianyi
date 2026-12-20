"""Grouped BF16 accumulation for LTX's input projection and T5 encoder."""

import ctypes

import torch

project = ctypes.CDLL("/opt/tianyi/hunyuan-video.so").project_ltx
project.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3
project.restype = ctypes.c_bool


def project_rows(layer, rows):
    x = rows.cpu().float().contiguous()
    weights = layer.weight.T.contiguous().cpu().float()
    output = torch.empty(
        (len(x), layer.out_features), device="cpu", dtype=torch.float32
    )
    if not project(
        x.data_ptr(),
        weights.data_ptr(),
        output.data_ptr(),
        len(x),
        layer.in_features,
        layer.out_features,
    ):
        raise ValueError(f"Unexpected LTX projection shape {layer.weight.shape}")
    values = output.bfloat16()
    if layer.bias is not None:
        values += layer.bias.cpu()
    return values.to(rows.device)


def configure_text_encoder(encoder):
    positions = None

    def select_tokens(module, args, kwargs):
        nonlocal positions
        positions = kwargs["attention_mask"][0].nonzero().flatten()

    def project_tokens(layer, args, output):
        rows = args[0][0].index_select(0, positions)
        result = output.clone()
        result[0].index_copy_(0, positions, project_rows(layer, rows))
        return result

    encoder.register_forward_pre_hook(select_tokens, with_kwargs=True)
    for layer in encoder.encoder.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.register_forward_hook(project_tokens)


def configure_first_step(transformer):
    def project_input(layer, args, output):
        handle.remove()
        return project_rows(layer, args[0][0]).unsqueeze(0)

    handle = transformer.proj_in.register_forward_hook(project_input)
