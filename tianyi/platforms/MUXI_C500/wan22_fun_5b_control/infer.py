"""Generate pose-guided Wan2.2 Fun 5B videos on MetaX C500."""

from functools import partial
from runpy import run_module

from accelerate import hooks

if __name__ == "__main__":
    # Keep the C500 allocator cache between sequential CPU offload transfers.
    hooks.set_module_tensor_to_device = partial(
        hooks.set_module_tensor_to_device, clear_cache=False
    )
    run_module(
        "tianyi.models.wan22_fun_5b_control.infer", run_name="__main__", alter_sys=True
    )
