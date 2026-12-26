"""Generate images with AnimaYume v0.2 on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.anima_yume.infer import load_pipeline
from tianyi.models.comfy_anima import generate
from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/anima_yume/config.json"


def mlu_device_index(device):
    if device is None:
        return torch.mlu.current_device()
    if isinstance(device, int):
        return device
    index = torch.device(device).index
    return torch.mlu.current_device() if index is None else index


def configure_comfy():
    # ComfyUI 0.37 still uses CUDA probes when choosing a dtype on MLU.
    torch.cuda.get_device_properties = (
        lambda device=None: torch.mlu.get_device_properties(mlu_device_index(device))
    )
    torch.cuda.get_device_name = lambda device=None: torch.mlu.get_device_name(
        mlu_device_index(device)
    )
    torch.cuda.is_bf16_supported = lambda *args, **kwargs: True
    torch.cuda.device_count = torch.mlu.device_count
    torch.cuda.current_device = torch.mlu.current_device
    torch.cuda.synchronize = lambda device=None: torch.mlu.synchronize()
    torch.cuda.set_device = lambda device: torch.mlu.set_device(
        mlu_device_index(device)
    )
    torch.cuda.empty_cache = torch.mlu.empty_cache
    torch.cuda.mem_get_info = lambda device=None: torch.mlu.mem_get_info(
        mlu_device_index(device)
    )
    torch.cuda.memory_stats = lambda device=None: torch.mlu.memory_stats(
        mlu_device_index(device)
    )
    torch.cuda.ipc_collect = torch.mlu.ipc_collect


if __name__ == "__main__":
    configure_comfy()
    run_cli(
        load_pipeline,
        CONFIG,
        __doc__,
        generate=partial(generate, sampling_context=torch.inference_mode),
    )
