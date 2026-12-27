import torch


def expand(raw, state, absmax, code):
    if (state["quant_type"], state["blocksize"], state["dtype"]) != (
        "nf4",
        64,
        "bfloat16",
    ):
        raise ValueError("Expected BF16 weights packed in 64-value NF4 blocks")
    blocks = raw.reshape(-1, 32)
    byte = torch.arange(256)
    pairs = torch.stack((code[byte >> 4], code[byte & 15]), dim=1)
    weights = torch.empty(len(blocks), 64, dtype=torch.bfloat16)
    for start in range(0, len(blocks), 65536):
        chunk = slice(start, start + 65536)
        weights[chunk] = pairs[blocks[chunk].long()].view(-1, 64) * absmax[chunk, None]
    return weights.reshape(state["shape"])
