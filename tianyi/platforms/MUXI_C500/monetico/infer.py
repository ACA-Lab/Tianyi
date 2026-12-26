"""Generate Monetico images on MetaX C500."""

import sys
from runpy import run_module


def main():
    # Keep the Meissonic SDPA path on MACA.
    sys.modules["flash_attn"] = None
    import torch
    from tianyi_meissonic import scheduler

    from .sampling import cpu_sampler

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    with cpu_sampler() as sampler:
        scheduler.torch = sampler
        run_module("tianyi.models.monetico.infer", run_name="__main__")


if __name__ == "__main__":
    main()
