from functools import lru_cache

import torch

from tianyi.platforms.Ascend_910B.comfy_klein import main


@lru_cache(maxsize=None)
def iq4_table(device, dtype):
    from gguf_nodes.dequant import KVALUES

    byte = torch.arange(256, device="cpu")
    values = KVALUES.cpu()
    return torch.stack((values[byte % 16], values[byte // 16]), dim=1).to(
        device=device, dtype=dtype
    )


def unpack(blocks, block_size, type_size, dtype=None):
    if (block_size, type_size) != (32, 18):
        raise ValueError("Expected 32 IQ4_NL weights per 18-byte block")
    scale = blocks[:, :2].contiguous().view(torch.float16).to(dtype)
    indices = blocks[:, 2:].reshape(-1).int()
    pairs = iq4_table(scale.device, scale.dtype).index_select(0, indices)
    # The low nibbles hold the first 16 weights, followed by the high nibbles.
    return scale * pairs.view(-1, 16, 2).transpose(1, 2).reshape(-1, 32)


def gguf_nodes(work, config, graph):
    from gguf_nodes import dequant
    from gguf_nodes.nodes import UnetLoaderGGUF

    dequant.dequantize_functions[dequant.gguf.GGMLQuantizationType.IQ4_NL] = unpack
    return {"UnetLoaderGGUF": UnetLoaderGGUF().load_unet}


if __name__ == "__main__":
    main("gguf_org_flux2_dev_iq4_nl", prompt_node="6", seed_node="25", setup=gguf_nodes)
