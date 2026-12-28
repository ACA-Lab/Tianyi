"""Upscale a clip with FlashVSR v1 Tiny and its buffered projector."""

import math
from pathlib import Path

import numpy as np
import torch
from _imm_normal import radius
from diffsynth.models.utils import init_weights_on_device
from diffsynth.models.wan_video_dit import WanModel, WanModelStateDictConverter
from diffsynth.pipelines.flashvsr_tiny import FlashVSRTinyPipeline
from safetensors.torch import load_file
from utils.utils import Buffer_LQ4x_Proj

from tianyi.models import flashvsr
from tianyi.models.flashvsr_tiny import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_words


class TinyPipeline(FlashVSRTinyPipeline):
    def generate_noise(self, shape, seed, device, dtype):
        count = math.prod(shape)
        lanes = min(108 * 2048, math.ceil(count / 256) * 256)
        threads = np.arange(lanes)
        turn = float(np.float32(2 * np.pi * 2**-32))
        parts = []
        for step in range(math.ceil(count / (4 * lanes))):
            words = philox_words(seed, threads, step)
            for x, y in (words[:2], words[2:]):
                r = radius(x)
                angle = ((y.astype(np.float32).astype(np.float64) + 0.5) * turn).astype(
                    np.float32
                )
                parts.extend((r * np.sin(angle), r * np.cos(angle)))
        array = np.concatenate(parts)[:count].reshape(shape)
        return torch.from_numpy(array).to(dtype).to(device)


def load_pipeline(path, device):
    state, config = WanModelStateDictConverter().from_civitai(load_file(path))
    with init_weights_on_device():
        dit = WanModel(**config)
    dit.load_state_dict(state, assign=True)
    pipe = TinyPipeline(device=device, torch_dtype=torch.bfloat16)
    pipe.dit = dit.eval().to(dtype=torch.bfloat16, device=device)
    return pipe


def load(config_path, projector):
    use_fp32()
    with torch.inference_mode():
        return flashvsr.load(
            config_path,
            projector,
            device="npu",
            pipeline=load_pipeline,
            manage_memory=False,
        )


def load_model():
    return load(Path(infer.__file__).with_name("config.json"), Buffer_LQ4x_Proj)


if __name__ == "__main__":
    flashvsr.main(load_model)
