"""Decode ERNIE prompts with BF16 matrix products in a separate CPU process."""

import ctypes
import os
from pathlib import Path

import torch
from comfy.options import enable_args_parsing
from safetensors.torch import load_file

linear = torch.nn.functional.linear
gemm = ctypes.CDLL(
    str(Path(torch.__file__).parent / "lib/libtorch_cpu.so")
).cblas_gemm_bf16bf16f32
int32, scalar, ptr = ctypes.c_int, ctypes.c_float, ctypes.c_void_p
gemm.argtypes = [int32] * 6 + [scalar, ptr, int32, ptr, int32, scalar, ptr, int32]
gemm.restype = None


def project(x, weight, bias=None):
    if x.dtype != torch.bfloat16 or weight.dtype != x.dtype or x.ndim < 2:
        return linear(x, weight, bias)
    n, k = weight.shape
    rows = x.numel() // k
    if rows == 1:
        # Use the same matrix kernel for a cached token as for a prompt block.
        block = x.reshape(1, k).expand(64, k)
        return project(block, weight, bias)[:1].view(*x.shape[:-1], n)
    if rows < 64:
        return linear(x, weight, bias)
    x, weight = x.contiguous(), weight.contiguous()
    out = torch.empty((*x.shape[:-1], n), dtype=torch.float32)
    # CBLAS row-major, A times B transposed, FP32 accumulation.
    gemm(
        101,
        111,
        112,
        rows,
        n,
        k,
        1,
        x.data_ptr(),
        k,
        weight.data_ptr(),
        k,
        0,
        out.data_ptr(),
        n,
    )
    if bias is not None:
        out.add_(bias)
    return out.bfloat16()


@torch.inference_mode()
def decode(model, embeds, max_length, stop_tokens, **sampling):
    from .sampling import draw, keep_incremental

    weight = model.model.embed_tokens.weight
    prefix = embeds.reshape(1, -1, weight.shape[1])
    cache = model.init_kv_cache(
        1, prefix.shape[1] + max_length, torch.device("cpu"), torch.bfloat16
    )
    mask = torch.zeros(len(weight), dtype=torch.bool)
    history = []
    x = prefix
    for step in range(max_length):
        hidden, _, cache = model.model(None, embeds=x.clone(), past_key_values=cache)
        logits = project(hidden[:, -1].contiguous(), weight)
        first, mode = draw(logits, mask, step, **sampling)
        token = first.token
        if mode:
            tokens = torch.tensor([history], dtype=torch.long)
            full = torch.cat((prefix, weight[tokens]), dim=1)
            last = model.model(None, embeds=full)[0][:, -1].contiguous()
            checked, _ = draw(
                project(last, weight),
                mask,
                step,
                **sampling,
                projection=(last, weight),
                prior=first if mode == "prefix" else None,
            )
            if mode == "penalty" or not keep_incremental(first, checked, mask):
                token = checked.token
        history.append(token)
        mask[token] = True
        if token in stop_tokens:
            break
        x = weight[token].reshape(1, 1, -1)
    return history


def main():
    enable_args_parsing()
    import comfy.sd
    from comfy.text_encoders.llama import Ministral3_3B

    torch.set_num_threads(6)
    job = Path(os.environ["ERNIE_PROMPT"])
    request = torch.load(job, weights_only=True)
    state = load_file(request.pop("checkpoint"), device="cpu")
    state.pop("tekken_model")
    model = Ministral3_3B({}, torch.bfloat16, "meta", comfy.ops.disable_weight_init)
    model.load_state_dict(
        {k: v.clone() for k, v in state.items()}, strict=True, assign=True
    )
    model.eval()
    torch.nn.functional.linear = project
    torch.save(decode(model, **request), job)


if __name__ == "__main__":
    main()
