"""Restore ordered video frames with Stream-DiffVSR on MLU590."""

import torch
from accelerate.utils import set_seed

from tianyi.models.stream_diffvsr.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def seed_mlu(seed):
    set_seed(seed)
    torch.mlu.manual_seed_all(seed)


if __name__ == "__main__":
    set_precision()
    torch.backends.mlu.matmul.allow_tf32 = True
    main(
        "mlu",
        lambda model: model.enable_xformers_memory_efficient_attention(),
        seed_mlu,
    )
