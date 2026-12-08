"""Generate SANA-Video 2B 720p clips on MLU590."""

import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    from tianyi.models.sana_video_2b_720p.infer import load_pipeline as load
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    pipe = load(config)
    decode = pipe.vae.decode

    def decode_with_reflection_pad(*args, **kwargs):
        original_pad = F.pad

        def pad(tensor, padding, mode="constant", value=None):
            if tensor.device.type != "mlu" or mode != "reflect":
                return original_pad(tensor, padding, mode, value)
            for dim, (left, right) in enumerate(
                zip(padding[::2], padding[1::2], strict=True), 1
            ):
                if not (left or right):
                    continue
                length = tensor.size(-dim)
                if not (0 <= left < length and 0 <= right < length):
                    raise ValueError(
                        "Reflection padding must be smaller than the input"
                    )
                indices = torch.cat(
                    (
                        torch.arange(left, 0, -1, device=tensor.device),
                        torch.arange(length, device=tensor.device),
                        torch.arange(
                            length - 2, length - 2 - right, -1, device=tensor.device
                        ),
                    )
                )
                tensor = tensor.index_select(-dim, indices)
            return tensor

        F.pad = pad
        try:
            return decode(*args, **kwargs)
        finally:
            F.pad = original_pad

    pipe.vae.decode = decode_with_reflection_pad
    return pipe


def main():
    for optional in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[optional] = None

    from diffusers.utils import export_to_video

    run_cli(
        load_pipeline,
        Path(__file__).resolve().parents[3] / "models/sana_video_2b_720p/config.json",
        save_video=export_to_video,
        offload_device="mlu:0",
        generator_device="mlu:0",
    )


if __name__ == "__main__":
    main()
