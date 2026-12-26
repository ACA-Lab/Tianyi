"""Route EasyVolcap's inference device calls to torch_mlu."""

from collections.abc import Callable
from contextlib import nullcontext
from functools import wraps

import torch
import torch_mlu  # noqa: F401


def install_device_api():
    calls = (
        "is_available",
        "device_count",
        "current_device",
        "set_device",
        "synchronize",
        "empty_cache",
        "manual_seed",
        "manual_seed_all",
        "memory_allocated",
        "max_memory_allocated",
        "reset_peak_memory_stats",
        "memory_reserved",
        "current_stream",
        "set_stream",
        "set_per_process_memory_fraction",
        "Stream",
    )
    for name in calls:
        if hasattr(torch.mlu, name):
            setattr(torch.cuda, name, getattr(torch.mlu, name))
    torch.cuda.amp.autocast = mlu_autocast
    torch.cuda.amp.GradScaler = torch.mlu.amp.GradScaler
    torch.cuda.amp.custom_fwd = torch.mlu.amp.custom_fwd
    torch.cuda.amp.custom_bwd = torch.mlu.amp.custom_bwd


def mlu_autocast(enabled=False, **kwargs):
    if enabled:
        return torch.mlu.amp.autocast(**kwargs)
    return nullcontext()


def mlu_device(value):
    if isinstance(value, str) and value.split(":", 1)[0] == "cuda":
        return "mlu" + value[4:]
    if isinstance(value, torch.device) and value.type == "cuda":
        return torch.device("mlu", value.index)
    return value


def install_tensor_movement():
    original_to = torch.Tensor.to

    @wraps(original_to)
    def mapped_to(tensor, *args, **kwargs):
        if args:
            args = (mlu_device(args[0]), *args[1:])
        if "device" in kwargs:
            kwargs["device"] = mlu_device(kwargs["device"])
        return original_to(tensor, *args, **kwargs)

    def to_mlu(value, device=None, **kwargs):
        if device is None:
            device = "mlu"
        elif isinstance(device, int):
            device = torch.device("mlu", device)
        return value.to(mlu_device(device), **kwargs)

    torch.Tensor.to = mapped_to
    torch.Tensor.cuda = to_mlu
    torch.nn.Module.cuda = to_mlu


def install_render_inputs():
    import sys

    import torchvision.io
    from easyvolcap.models.samplers.cost_volume_sampler import CostVolumeSampler
    from easyvolcap.utils import ibr_utils

    original_decode = torchvision.io.decode_jpeg
    original_get = ibr_utils.get_src_inps
    original_sample = CostVolumeSampler.sample_depth

    def decode_jpeg(data, *args, device="cpu", **kwargs):
        target = torch.device(mlu_device(device))
        if target.type != "mlu":
            return original_decode(data, *args, device=device, **kwargs)
        decoded = original_decode(data, *args, device="cpu", **kwargs)
        if isinstance(decoded, list):
            return [image.to(target) for image in decoded]
        return decoded.to(target)

    def get_src_inps(batch, key="src_inps"):
        images = original_get(batch, key)
        if isinstance(images, torch.Tensor) and images.device.type == "cpu":
            images = images.to("mlu")
            batch[key] = images
        return images

    def sample_depth(sampler, ray_o, ray_d, near, far, t, batch):
        rays = [value.to("mlu") for value in (ray_o, ray_d, near, far, t)]
        return original_sample(sampler, *rays, batch)

    torchvision.io.decode_jpeg = decode_jpeg
    ibr_utils.get_src_inps = get_src_inps
    CostVolumeSampler.sample_depth = sample_depth
    for name, module in tuple(sys.modules.items()):
        if name.startswith("easyvolcap.") and module is not None:
            if getattr(module, "decode_jpeg", None) is original_decode:
                module.decode_jpeg = decode_jpeg
            if getattr(module, "get_src_inps", None) is original_get:
                module.get_src_inps = get_src_inps


def configure_precision(setup: Callable):
    @wraps(setup)
    def setup_mlu(fix_random, allow_tf32, deterministic, benchmark, seed=0):
        result = setup(fix_random, allow_tf32, deterministic, benchmark, seed=seed)
        torch.backends.mlu.matmul.allow_tf32 = allow_tf32
        torch.backends.mlu.custom.allow_tf32 = allow_tf32
        torch.backends.cnnl.allow_tf32 = allow_tf32
        torch.backends.cnnl.deterministic = deterministic
        return result

    return setup_mlu
