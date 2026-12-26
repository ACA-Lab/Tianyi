"""Sample ImageNet classes with TerDiT 600M on MLU590."""

from functools import partial

import torch
import torch_mlu  # noqa: F401
from torch import distributed as dist

from tianyi.models.terdit_600m.infer import (
    generate,
    initialize_model_parallel,
    load_model,
    main,
)


def sample_name(index, label, seed):
    return f"sample_{index:03d}_seed{seed}_label{label:04d}.png"


if __name__ == "__main__":
    device = "mlu:0"
    torch.mlu.set_device(0)
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    dist.init_process_group("cncl")
    try:
        initialize_model_parallel(1)
        main(
            partial(load_model, device),
            partial(generate, device=device),
            __doc__,
            filename=sample_name,
        )
    finally:
        dist.destroy_process_group()
