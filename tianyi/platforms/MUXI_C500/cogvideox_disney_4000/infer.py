"""Generate CogVideoX Disney 4000 clips on MetaX C500."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.utils import import_utils

from tianyi.models.cogvideox_disney_4000 import infer
from tianyi.models.video_diffusion import load_cogvideox, run_cli


def request_inputs(row, sampling):
    if "initial_noise" not in row:
        return {}
    shape = (
        1,
        (sampling["num_frames"] - 1) // 4 + 1,
        16,
        sampling["height"] // 8,
        sampling["width"] // 8,
    )
    noise = torch.load(row["initial_noise"], map_location="cpu", weights_only=True)
    if noise.shape != shape or noise.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 initial noise with shape {shape}")
    return {"latents": noise}


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    with (
        patch.dict(sys.modules, deepspeed=None, transformer_engine=None),
        patch.object(import_utils, "_flash_attn_available", False),
        patch.object(import_utils, "_flash_attn_3_available", False),
        patch.object(import_utils, "_xformers_available", False),
    ):
        from peft.tuners.lora import model as lora

        with (
            patch.object(lora, "is_bnb_available", return_value=False),
            patch.object(lora, "is_bnb_4bit_available", return_value=False),
        ):
            run_cli(
                load_cogvideox,
                Path(infer.__file__).with_name("config.json"),
                request_inputs=request_inputs,
            )


if __name__ == "__main__":
    main()
