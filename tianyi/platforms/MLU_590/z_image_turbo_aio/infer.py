"""Run the two-stage Z-Image Turbo AIO graph on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.platforms.MLU_590.comfy_0185 import run_workflow
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models/z_image_turbo_aio"


def configure():
    from comfy import model_management, sd

    load = sd.load_state_dict_guess_config
    bf16 = model_management.should_use_bf16
    fp64 = model_management.supports_fp64

    def should_use_bf16(device=None, *args, **kwargs):
        if device is None or device.type == "mlu":
            return torch.mlu.get_device_properties(device).major > 3
        return bf16(device, *args, **kwargs)

    def supports_fp64(device=None):
        if device is not None and device.type == "mlu":
            return False
        return fp64(device)

    def load_checkpoint(state, *args, **kwargs):
        # Expand E4M3 on the host before ComfyUI selects a compute dtype.
        for key, weight in state.items():
            if weight.dtype != torch.float8_e4m3fn:
                continue
            if key.startswith("model.diffusion_model."):
                state[key] = weight.bfloat16()
            elif key.startswith("text_encoders."):
                state[key] = weight.half()
        return load(state, *args, **kwargs)

    model_management.should_use_bf16 = should_use_bf16
    model_management.supports_fp64 = supports_fp64
    sd.load_state_dict_guess_config = load_checkpoint


if __name__ == "__main__":
    for backend in ("xformers", "deepspeed", "transformer_engine", "triton"):
        sys.modules[backend] = None
    set_precision()
    torch.set_num_threads(4)
    run_workflow(
        MODEL,
        __doc__,
        prompt_node="2",
        seed_node=("6", "8"),
        save_node="10",
        configure=configure,
    )
