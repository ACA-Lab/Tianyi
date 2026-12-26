"""Generate images with Stable Diffusion 3.5 Large Q4_0 on MLU590."""

from pathlib import Path

import torch

from tianyi.models.sd35_large_q4_0.custom_nodes.clip_device import TextEncoderDevice
from tianyi.platforms.MLU_590.sd35_gguf import run

MODEL = Path(__file__).resolve().parents[3] / "models/sd35_large_q4_0"
CONFIG = Path(__file__).with_name("config.json")


class MLUTextEncoderDevice(TextEncoderDevice):
    def place(self, clip, device_index):
        if device_index != 1:
            raise ValueError("The A100 workflow expects text encoders on device 1.")
        clip = clip.clone()
        clip.patcher.load_device = torch.device("mlu", 0)
        clip.patcher.offload_device = torch.device("cpu")
        clip.load_model()
        return (clip,)


if __name__ == "__main__":
    run(
        MODEL,
        CONFIG,
        __doc__,
        extra_nodes={"TianyiTextEncoderDevice": MLUTextEncoderDevice},
    )
