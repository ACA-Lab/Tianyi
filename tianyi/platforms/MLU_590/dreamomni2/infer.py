"""Run DreamOmni2's instruction rewriting and image editing on one MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def move_vlm(vlm, device):
    vlm.to(device)
    # Module.to moves the RoPE buffers but leaves Qwen's aliases behind.
    for module in vlm.modules():
        if hasattr(module, "original_inv_freq"):
            module.original_inv_freq = module.inv_freq


def main():
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.dreamomni2.infer import main as edit

    set_precision()
    edit(device="mlu", vlm_device_map="auto", move_vlm=move_vlm)


if __name__ == "__main__":
    main()
