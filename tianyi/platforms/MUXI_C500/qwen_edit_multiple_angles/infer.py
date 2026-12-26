"""Run Qwen Multiple Angles on MetaX C500."""

from functools import partial
from runpy import run_module

import peft.tuners.lora.model as lora
from accelerate import hooks

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    hooks.set_module_tensor_to_device = partial(
        hooks.set_module_tensor_to_device, clear_cache=False
    )
    run_module(
        "tianyi.models.qwen_edit_multiple_angles.infer",
        run_name="__main__",
        alter_sys=True,
    )
