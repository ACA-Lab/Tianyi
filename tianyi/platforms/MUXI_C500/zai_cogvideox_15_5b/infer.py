"""Generate CogVideoX1.5-5B video on MetaX C500."""

import torch
from diffusers.utils import import_utils

from tianyi.models.zai_cogvideox_15_5b.infer import main


def request_inputs(request, _sampling):
    if "initial_noise" not in request:
        return {}
    noise = torch.load(request["initial_noise"], map_location="cpu", weights_only=True)
    if noise.shape != (1, 22, 16, 96, 170) or noise.dtype != torch.bfloat16:
        raise ValueError(
            "CogVideoX1.5-5B expects BF16 noise with shape (1, 22, 16, 96, 170)"
        )
    return {"latents": noise}


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    import_utils._flash_attn_available = False
    main(request_inputs=request_inputs)
