"""Generate RGB and alpha clips with TransPixar on MLU590."""

from functools import partial

import torch
from accelerate import hooks

from tianyi.models.transpixar.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def cpu_generator(seed):
    return torch.Generator("cpu").manual_seed(seed)


if __name__ == "__main__":
    set_precision()
    torch.set_num_threads(8)
    # Keep the allocator cache across sequential weight transfers.
    hooks.set_module_tensor_to_device = partial(
        hooks.set_module_tensor_to_device, clear_cache=False
    )
    main(device="mlu:0", make_generator=cpu_generator)
