"""Run Klein 4B Object Remove LoRA on MetaX C500."""

from runpy import run_module

import torch

if __name__ == "__main__":
    torch.set_num_threads(4)
    run_module(
        "tianyi.models.klein_object_remove_lora.infer",
        run_name="__main__",
        alter_sys=True,
    )
