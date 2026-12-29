import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from tianyi.platforms.Ascend_910B.noise import sfu_noise


def noise(shape, device, seed, counter):
    return sfu_noise(
        shape,
        device=device,
        generator=torch.Generator().manual_seed(seed),
        dtype=torch.float32,
        counter=counter,
    )


def attention(query, key, value):
    if query.ndim == 4:
        output = sdpa(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        return output.transpose(1, 2)

    query, key, value = (tensor.unsqueeze(1) for tensor in (query, key, value))
    if query.dtype == torch.float32:
        # Split only queries so each row still attends to all keys.
        with torch.autocast(query.device.type, enabled=False):
            output = torch.cat(
                [sdpa(q, key, value) for q in query.split(512, 2)], dim=2
            )
    else:
        output = sdpa(query, key, value)
    return output.squeeze(1)
